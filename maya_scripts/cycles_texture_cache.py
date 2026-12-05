"""Ownership, leases and eviction for Moldavite's filtered texture copies."""

from __future__ import annotations

import errno
import fcntl
import os
import re
import shutil
import stat
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from uuid import uuid4

_CACHE_MARKER = ".silica-filtered-cache"
_CACHE_ID = b"Moldavite filtered texture cache v1\n"
_README = b"Managed by Moldavite. Files here are deleted automatically.\n"
_COPY_NAME = re.compile(r"((?:associated|gamma)_[0-9a-f]{64})(?:\.([0-9]{4}))?(\.(?:tif|exr))$")
_LEASE_PREFIX = ".filtered-lease-"
_STAGING_PREFIXES = (".silica-associated-", ".silica-gamma-")
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_PRUNE_INTERVAL = 60.0
_PRUNE_BYTES = 256 * 1024**2
_LAST_PRUNE = {}
_COLLECTING_LEASE = ContextVar("silica_collecting_texture_lease", default=None)
_PINNED_DIRECTORIES = {}
_PIN_LOCK = Lock()


class _DirectoryReplaced(OSError):
    pass


def owned_directory(cache_root):
    """Create the managed subdirectory, leaving a pre-existing foreign directory alone."""
    root = cache_root / "filtered"
    with locked(root, create=True):
        return root


def directory_identity(fd):
    info = os.fstat(fd)
    return info.st_dev, info.st_ino


def reopen_directory(fd):
    # Each caller needs its own flock, even within this process.
    return os.open(".", _DIRECTORY, dir_fd=fd)


def _validate(fd, root):
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise OSError(f"Filtered cache directory has unsafe ownership or permissions: {root}")
    marker = os.open(_CACHE_MARKER, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(marker, "rb") as stream:
        if not stat.S_ISREG(os.fstat(marker).st_mode) or stream.read(len(_CACHE_ID) + 1) != _CACHE_ID:
            raise OSError(f"Unrecognized filtered cache: {root}")


def _write_notice(fd, name, contents):
    try:
        notice = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    except FileExistsError:
        return
    with os.fdopen(notice, "wb") as stream:
        stream.write(contents)


def _open_root(root, create):
    if create:
        root.parent.mkdir(parents=True, exist_ok=True)
    parent = os.open(root.parent, _DIRECTORY)
    try:
        created = False
        if create:
            try:
                os.mkdir(root.name, mode=0o700, dir_fd=parent)
                created = True
            except FileExistsError:
                pass
        fd = os.open(root.name, _DIRECTORY, dir_fd=parent)
        try:
            if created:
                _write_notice(fd, _CACHE_MARKER, _CACHE_ID)
            _validate(fd, root)
            return fd
        except BaseException:
            os.close(fd)
            raise
    finally:
        os.close(parent)


def _open_locked_directory(root, create, expected):
    if root.name != "filtered":
        raise OSError(f"Expected a filtered cache subdirectory: {root}")
    if Path(os.path.realpath(root)) != root:
        if expected is not None:
            raise _DirectoryReplaced(f"Filtered cache directory was replaced: {root}")
        raise OSError(f"Expected a non-symlink filtered cache subdirectory: {root}")
    with _PIN_LOCK:
        if create:
            # Opening the configured root selects it. Lease and cleanup operations can still open older roots.
            for previous in _PINNED_DIRECTORIES.keys() - {root}:
                os.close(_PINNED_DIRECTORIES.pop(previous)[0])
        pinned = _PINNED_DIRECTORIES.get(root)
        current = entry(None, root)
        identity = (current.st_dev, current.st_ino) if current is not None else None
        if expected is not None and expected != identity:
            raise _DirectoryReplaced(f"Filtered cache directory was replaced: {root}")
        if pinned is None or pinned[1] != identity:
            fd = _open_root(root, create)
            identity = directory_identity(fd)
            current = entry(None, root)
            if current is None or identity != (current.st_dev, current.st_ino) or (
                    expected is not None and expected != identity):
                os.close(fd)
                raise _DirectoryReplaced(f"Filtered cache directory was replaced: {root}")
            if pinned is None and not create:
                return fd
            _PINNED_DIRECTORIES[root] = fd, identity
            if pinned is not None:
                os.close(pinned[0])
            pinned = fd, identity
        return reopen_directory(pinned[0])


@contextmanager
def locked(root, *, create=False, expected=None):
    """Lock an owned directory through its session descriptor."""
    fd = _open_locked_directory(root, create, expected)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        info = entry(None, root)
        if info is None or directory_identity(fd) != (info.st_dev, info.st_ino):
            raise _DirectoryReplaced(f"Filtered cache directory was replaced: {root}")
        _validate(fd, root)
        # User files placed in Moldavite's managed folder may be deleted automatically.
        _write_notice(fd, "README.txt", _README)
        yield fd
    finally:
        os.close(fd)


def entry(fd, name):
    try:
        return os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


# cycles_textures._filtered_jobs names every filtered copy by a digest of its source revision and conversion:
# "<associated|gamma>_<sha256>[.<UDIM>|.<tile>].<tif|exr>". The same name always holds the same pixels.
FILTERED_COPY_NAME = re.compile(r"(?:associated|gamma)_[0-9a-f]{64}(?:\.(?:<UDIM>|[0-9]{4}))?\.(?:tif|exr)")


def is_filtered_copy(path) -> bool:
    """Whether the name identifies a copy in an owned filtered texture cache."""
    path = Path(path)
    if path.parent.name != "filtered" or not FILTERED_COPY_NAME.fullmatch(path.name):
        return False
    try:
        fd = _open_root(path.parent, create=False)
    except OSError:
        return False
    os.close(fd)
    return True


def copy_info(fd, name):
    info = entry(fd, name)
    if info is not None and not stat.S_ISREG(info.st_mode):
        raise OSError(f"Foreign entry at a filtered texture name: {name}")
    return info


def link_or_copy(source, target, *, src_fd=None, dst_fd=None):
    """Create a new file, using a hard link when both directories share a filesystem."""
    try:
        os.link(source, target, src_dir_fd=src_fd, dst_dir_fd=dst_fd, follow_symlinks=False)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src_fd)
    with os.fdopen(fd, "rb") as incoming:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"Expected a regular texture file: {source}")
        output = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dst_fd)
        try:
            with os.fdopen(output, "wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
        except BaseException:
            os.unlink(target, dir_fd=dst_fd)
            raise


def make_staging(fd, prefix):
    """Create and lock staging before another client can see it as abandoned."""
    name = f".silica-{prefix}-{uuid4().hex}"
    os.mkdir(name, mode=0o700, dir_fd=fd)
    staging = os.open(name, _DIRECTORY, dir_fd=fd)
    try:
        fcntl.flock(staging, fcntl.LOCK_EX)
    except OSError:
        os.close(staging)
        raise
    return name, staging


def discard_staging(fd, name):
    shutil.rmtree(name, dir_fd=fd)


def finish_staging(parent, name, staging):
    """Clean up the working directory even if the configured path now points elsewhere."""
    try:
        fcntl.flock(parent, fcntl.LOCK_EX)
        info = entry(parent, name)
        if info is not None and directory_identity(staging) == (info.st_dev, info.st_ino):
            discard_staging(parent, name)
    except OSError:
        pass


class TextureLease:
    """One flock and a set of protected names per directory, for a session or one render job."""

    def __init__(self):
        self._files = {}
        self._oversize = {}
        self._kept_fallbacks = set()

    def pin(self, root, directory, key, name, oversize=False):
        location = root, directory_identity(directory)
        if location not in self._files:
            filename = _LEASE_PREFIX + uuid4().hex
            fd = os.open(filename, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                # Keep this directory identity alive even after the configured root changes.
                directory_pin = reopen_directory(directory)
            except OSError:
                os.close(fd)
                raise
            self._files[location] = fd, {}, directory_pin
        fd, names, _ = self._files[location]
        previous = names.get(key)
        if previous != name:
            names[key] = name
            # The directory lock serializes readers, writes and publication.
            if previous is None:
                with os.fdopen(os.dup(fd), "wb") as stream:
                    stream.seek(0, os.SEEK_END)
                    stream.write(f"{name}\n".encode("ascii"))
            else:
                self._write_names(fd, names)
        if oversize and (location, name) not in self._kept_fallbacks:
            self._oversize.setdefault(location, set()).add(name)

    def _keep_fallback(self, location, name):
        """A kept stage still points here. Leave this copy to normal cache maintenance."""
        self._kept_fallbacks.add((location, name))
        if location in self._oversize:
            self._oversize[location].discard(name)

    @staticmethod
    def _write_names(fd, names):
        contents = "".join(f"{name}\n" for name in sorted(set(names.values()))).encode("ascii")
        with os.fdopen(os.dup(fd), "wb") as stream:
            stream.seek(0)
            stream.write(contents)
            stream.truncate()

    def update_assets(self, assets, added=None):
        """Keep only the named assets already held by this lease or by the source lease."""
        added = added if added is not None else self
        paths = {Path(path) for path in assets}
        for location in self._files.keys() | added._files.keys():
            root, identity = location
            existing = self._files.get(location, (None, {}))[1]
            new = added._files.get(location, (None, {}))[1]
            keep = {name for name in set(existing.values()).union(new.values()) if root / name in paths}
            oversize = self._oversize.get(location, set())
            new_oversize = (oversize | added._oversize.get(location, set())) & keep
            try:
                with locked(root, expected=identity) as directory:
                    for name in keep - existing.keys():
                        self.pin(root, directory, name, name)
                    if location in self._files:
                        fd, names, _ = self._files[location]
                        if keep != names.keys():
                            names.clear()
                            names.update((name, name) for name in keep)
                            self._write_names(fd, names)
            except _DirectoryReplaced:
                keep.clear()
                new_oversize.clear()
            if new_oversize:
                self._oversize[location] = new_oversize
            else:
                self._oversize.pop(location, None)
            if added is not self and location in added._oversize:
                added._oversize[location].difference_update(new_oversize)
                if not added._oversize[location]:
                    del added._oversize[location]
            released = self._files.pop(location, None) if not keep else None
            if released is not None:
                os.close(released[0])
            try:
                if retired_names := oversize - new_oversize:
                    _discard(root, retired_names, expected=identity)
            finally:
                if released is not None:
                    os.close(released[2])

    def fds(self):
        return tuple(fd for fd, _, _ in self._files.values())

    def assets(self):
        return frozenset(str(root / name) for (root, _), (_, names, _) in self._files.items() for name in names.values())

    def copy_asset(self, asset, destination, tiles):
        """Preserve a leased image or all aliases of a leased UDIM template."""
        asset = Path(asset)
        for location, (_, names, _) in reversed(self._files.items()):
            root, identity = location
            if asset.parent != root or asset.name not in names.values():
                continue
            try:
                destination.mkdir(exist_ok=True)
                target = os.open(destination, _DIRECTORY)
                try:
                    with locked(root, expected=identity) as directory:
                        fcntl.flock(target, fcntl.LOCK_EX)
                        _copy_asset_files(directory, asset.name, target, tiles)
                finally:
                    os.close(target)
            except OSError:
                self._keep_fallback(location, asset.name)
                raise
            return
        raise OSError(f"Filtered texture is no longer leased: {asset}")

    def oversize(self):
        return {str(root): sorted(names) for (root, _), names in self._oversize.items() if names}

    @contextmanager
    def collect(self):
        token = _COLLECTING_LEASE.set(self)
        try:
            yield self
        finally:
            _COLLECTING_LEASE.reset(token)

    def close(self):
        oversize, self._oversize = self._oversize, {}
        self._kept_fallbacks.clear()
        files, self._files = self._files, {}
        for fd, _, _ in files.values():
            os.close(fd)
        try:
            for (root, identity), names in oversize.items():
                if names:
                    _discard(root, names, expected=identity)
        finally:
            for _, _, directory_pin in files.values():
                os.close(directory_pin)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def __del__(self):
        self.close()


_SESSION_LEASE = TextureLease()


def pin(root, directory, key, name, *, oversize):
    lease = _COLLECTING_LEASE.get()
    if lease is not None:
        lease.pin(root, directory, name, name, oversize)
    else:
        _SESSION_LEASE.pin(root, directory, key, name)


def current_fds():
    lease = _COLLECTING_LEASE.get()
    return lease.fds() if lease is not None else ()


def has_scoped_lease():
    return _COLLECTING_LEASE.get() is not None


def current_lease():
    return _COLLECTING_LEASE.get()


def _active_copies(directory, names):
    active = set()
    for name in names:
        if not name.startswith(_LEASE_PREFIX):
            continue
        info = entry(directory, name)
        if info is None or not stat.S_ISREG(info.st_mode):
            continue
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "r", encoding="ascii", errors="replace") as stream:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                active.update(stream.read().splitlines())
            else:
                os.unlink(name, dir_fd=directory)
    return active


def _copy_asset_files(source, name, target, tiles):
    copies = [name]
    if "<UDIM>" in name:
        if tiles:
            copies = [name.replace("<UDIM>", str(tile)) for tile in sorted(set(tiles))]
        else:
            pattern = re.compile(re.escape(name).replace("<UDIM>", r"[0-9]{4}"))
            copies = sorted(filename for filename in os.listdir(source) if pattern.fullmatch(filename))
    if not copies:
        raise OSError(f"No filtered UDIM tiles for {name}")
    staged = []
    try:
        for filename in copies:
            info = copy_info(source, filename)
            if info is None or not info.st_size:
                raise OSError(f"Missing filtered texture: {filename}")
            existing = copy_info(target, filename)
            if existing is not None and info.st_size == existing.st_size and (
                    (info.st_dev, info.st_ino) == (existing.st_dev, existing.st_ino)
                    or _equal_copies(filename, source, target)):
                continue
            temporary = f".silica-kept-{uuid4().hex}"
            link_or_copy(filename, temporary, src_fd=source, dst_fd=target)
            staged.append((filename, temporary))

        for filename, temporary in staged:
            copy_info(target, filename)
            os.rename(temporary, filename, src_dir_fd=target, dst_dir_fd=target)
    except BaseException:
        for _, temporary in staged:
            try:
                os.unlink(temporary, dir_fd=target)
            except FileNotFoundError:
                pass
        raise


def _equal_copies(name, source, target):
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=source), "rb") as a, \
            os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=target), "rb") as b:
        for chunk in iter(lambda: a.read(1024 * 1024), b""):
            if chunk != b.read(len(chunk)):
                return False
        return not b.read(1)


def _clean_staging(directory, names):
    for name in names:
        if not name.startswith(_STAGING_PREFIXES):
            continue
        info = entry(directory, name)
        if info is None or not stat.S_ISDIR(info.st_mode):
            continue
        fd = os.open(name, _DIRECTORY, dir_fd=directory)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            discard_staging(directory, name)
        finally:
            os.close(fd)


def _copy_groups(directory, names):
    groups, inodes = {}, {}
    for filename in names:
        match = _COPY_NAME.fullmatch(filename)
        if not match:
            continue
        info = entry(directory, filename)
        if info is None or not stat.S_ISREG(info.st_mode):
            continue
        stem, tile, extension = match.groups()
        name = f"{stem}.<UDIM>{extension}" if tile else filename
        inode = info.st_dev, info.st_ino
        size, count = inodes.get(inode, (info.st_size, 0))
        inodes[inode] = size, count + 1
        groups.setdefault(name, []).append((filename, info.st_atime_ns, inode))
    return groups, inodes


def _prune(directory, limit=None, discard=()):
    names = os.listdir(directory)
    active = _active_copies(directory, names)
    _clean_staging(directory, names)
    groups, inodes = _copy_groups(directory, names)
    if limit is not None:
        oversized = {name for name, entries in groups.items()
                     if sum(inodes[inode][0] for inode in {item[2] for item in entries}) > limit}
        discard = oversized | set(discard)
    else:
        oversized = set()
    protected = {inode for name in active for _, _, inode in groups.get(name, ())}
    transient = {inode for name in oversized & active for _, _, inode in groups[name]}
    unwanted = {inode for name in discard for _, _, inode in groups.get(name, ())} - protected
    total = sum(size for inode, (size, _) in inodes.items() if inode not in transient)
    # Keep the canonical tile while an atlas uses its inode. Remove unleased oversize copies
    # first, including their canonical links unless another atlas needs those tiles.
    ordered = sorted(groups.items(), key=lambda item: (
        not (item[0] in discard or all(entry[2] in unwanted for entry in item[1])),
        max(entry[1] for entry in item[1])))
    for name, entries in ordered:
        forced = name in discard or all(item[2] in unwanted for item in entries)
        if not forced and (limit is None or total <= limit):
            break
        if name in active or ("<UDIM>" not in name and entries[0][2] in protected):
            continue
        for filename, _, inode in entries:
            os.unlink(filename, dir_fd=directory)
            size, count = inodes[inode]
            inodes[inode] = size, count - 1
            if count == 1 and inode not in transient:
                total -= size


def prune(root, limit):
    """Evict from an owned folder. An unmarked folder is never scanned."""
    try:
        with locked(root) as directory:
            _prune(directory, limit)
    except OSError:
        pass


def discard_oversize(roots):
    for root, names in roots.items():
        _discard(Path(root), names)


def _discard(root, names, *, expected=None):
    try:
        with locked(root, expected=expected) as directory:
            _prune(directory, discard=names)
    except OSError:
        pass


def maybe_prune(root, directory, limit, new_bytes=0):
    now = time.monotonic()
    previous, pending = _LAST_PRUNE.get(root, (float("-inf"), 0))
    pending += new_bytes
    if now - previous >= _PRUNE_INTERVAL or pending >= _PRUNE_BYTES:
        try:
            _prune(directory, limit)
        except OSError:
            pass  # Maintenance must not invalidate a published image.
        previous, pending = now, 0
    _LAST_PRUNE[root] = previous, pending
