// Moldavite's Hydra scene index for the Cycles viewport (MayaHydra + hdCycles).
//
// MayaHydra translates Maya lights and materials itself; this filter, registered for the "Cycles"
// renderer, lays Moldavite's own values over its prims so the viewport follows the final frame's
// rules (maya_scripts/silica_viewport_overrides.py computes them with the export's code and hands
// them over through the C functions at the end of this file, called with ctypes).
//
// Lights: the "light" container's parameters (intensity, exposure, normalize, size, cone, colour
// temperature ...), primvars (cycles:shaping:conePower) and, for point and spot lights, the
// transform without its scale (the export strips it the same way).
// Cameras: the "camera" container's lens values (MayaHydra gives focal length and apertures in
// millimetres where hdCycles reads scene units, which made depth of field ten times too strong),
// the final frame's depth of field rule and Maya's overscan, 2D pan/zoom and camera scale.
// Materials: Moldavite's Cycles networks (cycles_materials, render context "cycles", which hdCycles
// prefers) from an in-memory USD stage Python authors at MayaHydra's material paths and shares
// through the UsdUtils stage cache; read with a UsdImagingStageSceneIndex and laid over
// MayaHydra's UsdPreviewSurface networks.
// Objects (meshes, by shape): Moldavite's flags as constant primvars (ray visibility, holdout, shadow
// catcher; the patched hdCycles applies them as the final-frame driver does) and, for mesh lights,
// a binding to an emission material on Moldavite's stage, laid over all of a shape's render items.
// Linking: lightLink and shadowLink tokens on lights, included categories on geometry, and
// collection expressions on mesh emitters, in the format the patched hdCycles already reads.
// Implicit surfaces: UsdGeom Sphere, Cube, Cone, Cylinder, Capsule and Plane (in USD proxies) become
// meshes before anything else, as Storm's own plugin does; hdCycles has no such rprims and left them
// out of the viewport. The final-frame driver meshes them the same way.
// Moldavite's own prims: what MayaHydra does not give hdCycles at all (Maya's NURBS curves come as
// prims without a type or data) Python authors on the same stage under /SilicaViewport; this
// index adds that subtree to the scene and passes on the stage's change notices for it. Moldavite
// authors the final frame's selected dome there and prunes MayaHydra's native dome sprims.
//
// Viewport redraw: MayaHydra redraws a viewport that has not converged from a 0.1 s timer, so a
// new Cycles image waited up to 0.1 s for the screen. The patched hdCycles calls back when it hands
// an image to Hydra; this library then queues one viewport refresh on Maya's main thread (see
// "viewport redraw" below).
//
// Built by hydra/build-silica-hydra.zsh against MayaUSD's USD; MayaHydra finds it through the
// Cycles install's hydra folder (plugInfo.json "loadWithRenderer": "Cycles").
#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/js/json.h>
#include <pxr/base/tf/getenv.h>
#include <pxr/imaging/hd/cameraSchema.h>
#include <pxr/imaging/hd/categoriesSchema.h>
#include <pxr/imaging/hd/collectionSchema.h>
#include <pxr/imaging/hd/collectionsSchema.h>
#include <pxr/imaging/hd/dataSource.h>
#include <pxr/imaging/hd/dataSourceLocator.h>
#include <pxr/imaging/hd/filteringSceneIndex.h>
#include <pxr/imaging/hd/light.h>
#include <pxr/imaging/hd/lightSchema.h>
#include <pxr/imaging/hd/overlayContainerDataSource.h>
#include <pxr/imaging/hd/primvarSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/sceneIndexPlugin.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/imaging/hdsi/implicitSurfaceSceneIndex.h>
#include <pxr/imaging/hdsi/primTypeAndPathPruningSceneIndex.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
#include <pxr/imaging/hd/materialBindingsSchema.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/pathExpression.h>
#include <pxr/usd/usd/stageCache.h>
#include <pxr/usd/usdUtils/stageCache.h>
#include <pxr/usdImaging/usdImaging/materialBindingsResolvingSceneIndex.h>
#include <pxr/usdImaging/usdImaging/stageSceneIndex.h>

#include <maya/MStatus.h>  // the type only (inline members): this library links no Maya library

#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <dlfcn.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

// The subtree of Moldavite's own prims on the stage (curves ...), added to MayaHydra's scene.
const SdfPath &silica_root()
{
  static const SdfPath root("/SilicaViewport");
  return root;
}

// Moldavite's values for a light or camera prim: parameters laid over its "light" or "camera"
// container, primvars, and an optional transform without scale.
struct PrimOverride {
  TfToken container;
  std::vector<std::pair<TfToken, VtValue>> params;
  std::vector<std::pair<TfToken, VtValue>> primvars;
  TfToken lightLink, shadowLink;
  bool stripScale = false;
};

class SilicaSceneIndex;


// Moldavite's values for a shape and its render items, or for an exact /SilicaViewport prim.
struct ObjectOverride {
  std::vector<std::pair<TfToken, VtValue>> primvars;
  SdfPath material;  // empty: MayaHydra's binding stays
  TfTokenVector categories;
  std::map<TfToken, SdfPathExpression> collections;
};

// Overrides by prim path, and the live scene indices to tell when they change.
// Whether an object override hides its shape from every ray (the viewport draws Moldavite's displaced
// copy instead).
bool all_rays_off(const ObjectOverride &values)
{
  static const TfToken rays[] = {TfToken("cycles:visibility:camera"), TfToken("cycles:visibility:shadow"),
                                 TfToken("cycles:visibility:diffuse"), TfToken("cycles:visibility:glossy"),
                                 TfToken("cycles:visibility:transmission")};
  for (const TfToken &ray : rays) {
    bool off = false;
    for (const auto &item : values.primvars) {
      if (item.first == ray && item.second.IsHolding<bool>() && !item.second.UncheckedGet<bool>()) {
        off = true;
      }
    }
    if (!off) {
      return false;
    }
  }
  return true;
}

struct Registry {
  // Recursive: dirtying a scene index runs its observers, which may read prims back.
  std::recursive_mutex mutex;
  std::map<SdfPath, PrimOverride> prims;  // lights and cameras
  std::map<SdfPath, ObjectOverride> objects;  // by MayaHydra shape path
  // Materials: MayaHydra's material paths Moldavite's stage has a network for, and that stage.
  std::set<SdfPath> materials;
  UsdImagingStageSceneIndexRefPtr materialStage;
  // Moldavite's own prims are read through UsdImaging's material binding resolver over that stage
  // (the stage index alone gives USD's unresolved bindings, which hdCycles does not read).
  HdSceneIndexBaseRefPtr silicaScene;
  // A StageForwarder (observers are weakly held, so it lives as long as the registry): observes
  // silicaScene and passes on its /SilicaViewport notices.
  HdSceneIndexObserver *forwarder = nullptr;
  bool pruneNativeDomes = false;
  std::set<SilicaSceneIndex *> indices;
  unsigned long version = 0;
};

Registry &registry()
{
  static Registry *instance = new Registry();  // never destroyed: plugins unload in any order
  return *instance;
}

bool is_light(const TfToken &type)
{
  static const std::set<TfToken> lights = {HdPrimTypeTokens->sphereLight, HdPrimTypeTokens->rectLight,
                                           HdPrimTypeTokens->diskLight, HdPrimTypeTokens->distantLight,
                                           HdPrimTypeTokens->domeLight, HdPrimTypeTokens->cylinderLight};
  return lights.count(type) > 0;
}

// A JSON value as Hydra expects: bool, float, vector, token or asset path.
VtValue to_value(const std::string &name, const JsValue &value)
{
  if (value.IsBool()) {
    return VtValue(value.GetBool());
  }
  if (value.IsReal() || value.IsInt() || value.IsUInt64()) {
    return VtValue(float(value.IsReal() ? value.GetReal() : double(value.IsInt() ? value.GetInt() : value.GetUInt64())));
  }
  if (value.IsArray()) {
    const JsArray &items = value.GetJsArray();
    const bool clipRange = name == "clippingRange";
    const size_t count = clipRange ? 2 : 3;
    if (items.size() != count) {
      return VtValue();
    }
    // Read only the elements there are: clippingRange has two (reading a third went past the end,
    // so the scaled camera's clip never reached hdCycles and the view was empty).
    GfVec3f v(0.0f);
    for (size_t i = 0; i < count; ++i) {
      if (items[i].IsReal()) {
        v[i] = float(items[i].GetReal());
      }
      else if (items[i].IsInt()) {
        v[i] = float(items[i].GetInt());
      }
      else {
        return VtValue();  // not three numbers: no value rather than a wrong one
      }
    }
    return clipRange ? VtValue(GfVec2f(v[0], v[1])) : VtValue(v);
  }
  if (value.IsString()) {
    if (name == "texture:file" || name == "shaping:ies:file") {
      return VtValue(SdfAssetPath(value.GetString()));
    }
    return VtValue(TfToken(value.GetString()));
  }
  return VtValue();
}

std::vector<std::pair<TfToken, VtValue>> to_values(const JsObject &object)
{
  std::vector<std::pair<TfToken, VtValue>> values;
  for (const auto &item : object) {
    VtValue value = to_value(item.first, item.second);
    if (!value.IsEmpty()) {
      values.emplace_back(TfToken(item.first), value);
    }
  }
  return values;
}

// A typed data source for the value: hdCycles reads cameras (and newer code anything) through
// the typed schema accessors (HdCameraSchema::GetFocalLength() casts to a float data source), which
// return nothing for an untyped one; the camera then kept MayaHydra's values.
HdDataSourceBaseHandle sampled(const VtValue &value)
{
  if (value.IsHolding<float>()) {
    return HdRetainedTypedSampledDataSource<float>::New(value.UncheckedGet<float>());
  }
  if (value.IsHolding<bool>()) {
    return HdRetainedTypedSampledDataSource<bool>::New(value.UncheckedGet<bool>());
  }
  if (value.IsHolding<GfVec2f>()) {
    return HdRetainedTypedSampledDataSource<GfVec2f>::New(value.UncheckedGet<GfVec2f>());
  }
  if (value.IsHolding<GfVec3f>()) {
    return HdRetainedTypedSampledDataSource<GfVec3f>::New(value.UncheckedGet<GfVec3f>());
  }
  if (value.IsHolding<TfToken>()) {
    return HdRetainedTypedSampledDataSource<TfToken>::New(value.UncheckedGet<TfToken>());
  }
  if (value.IsHolding<SdfAssetPath>()) {
    return HdRetainedTypedSampledDataSource<SdfAssetPath>::New(value.UncheckedGet<SdfAssetPath>());
  }
  return HdRetainedSampledDataSource::New(value);
}

HdContainerDataSourceHandle params_container(const std::vector<std::pair<TfToken, VtValue>> &params)
{
  TfTokenVector names;
  std::vector<HdDataSourceBaseHandle> values;
  for (const auto &item : params) {
    names.push_back(item.first);
    values.push_back(sampled(item.second));
  }
  return HdRetainedContainerDataSource::New(names.size(), names.data(), values.data());
}

HdContainerDataSourceHandle primvars_container(const std::vector<std::pair<TfToken, VtValue>> &primvars)
{
  TfTokenVector names;
  std::vector<HdDataSourceBaseHandle> values;
  for (const auto &item : primvars) {
    names.push_back(item.first);
    values.push_back(HdRetainedContainerDataSource::New(
        HdPrimvarSchemaTokens->primvarValue, sampled(item.second), HdPrimvarSchemaTokens->interpolation,
        HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarSchemaTokens->constant)));
  }
  return HdRetainedContainerDataSource::New(names.size(), names.data(), values.data());
}

// Remove scale from a light or camera transform. Cameras also discard shear.
class StrippedXform : public HdMatrixDataSource {
 public:
  HD_DECLARE_DATASOURCE(StrippedXform);

  VtValue GetValue(Time shutterOffset) override
  {
    return VtValue(GetTypedValue(shutterOffset));
  }

  GfMatrix4d GetTypedValue(Time shutterOffset) override
  {
    GfMatrix4d m = _input ? _input->GetTypedValue(shutterOffset) : GfMatrix4d(1.0);
    if (_camera) {
      return m.GetOrthonormalized(false);
    }
    for (int row = 0; row < 3; ++row) {
      const double length = std::sqrt(m[row][0] * m[row][0] + m[row][1] * m[row][1] + m[row][2] * m[row][2]);
      if (length > 0.0) {
        for (int c = 0; c < 3; ++c) {
          m[row][c] /= length;
        }
      }
    }
    return m;
  }

  bool GetContributingSampleTimesForInterval(Time startTime, Time endTime, std::vector<Time> *outSampleTimes) override
  {
    return _input ? _input->GetContributingSampleTimesForInterval(startTime, endTime, outSampleTimes) : false;
  }

 private:
  StrippedXform(const HdMatrixDataSourceHandle &input, bool camera) : _input(input), _camera(camera) {}
  HdMatrixDataSourceHandle _input;
  bool _camera;
};

TF_DECLARE_REF_PTRS(SilicaSceneIndex);

HdSceneIndexObserver::AddedPrimEntries silica_subtree(const HdSceneIndexBaseRefPtr &stage);

void prune_native_domes(const HdsiPrimTypeAndPathPruningSceneIndexRefPtr &pruner, bool enabled)
{
  HdsiPrimTypeAndPathPruningSceneIndex::PathPredicate predicate;
  if (enabled) {
    predicate = [](const SdfPath &path) {
      static const SdfPath sprims("/MayaHydraViewportRenderer/sprims");
      return path.HasPrefix(sprims);
    };
  }
  pruner->SetPathPredicate(std::move(predicate));
}

class SilicaSceneIndex : public HdSingleInputFilteringSceneIndexBase {
 public:
  static SilicaSceneIndexRefPtr New(const HdSceneIndexBaseRefPtr &input)
  {
    auto pruner = HdsiPrimTypeAndPathPruningSceneIndex::New(
        input, HdRetainedContainerDataSource::New(
                   HdsiPrimTypeAndPathPruningSceneIndexTokens->primTypes,
                   HdRetainedTypedSampledDataSource<TfTokenVector>::New({HdPrimTypeTokens->domeLight})));
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    if (registry().pruneNativeDomes) {
      prune_native_domes(pruner, true);
    }
    return TfCreateRefPtr(new SilicaSceneIndex(pruner));
  }

  void PruneNativeDomes(bool enabled)
  {
    prune_native_domes(_domePruner, enabled);
  }

  ~SilicaSceneIndex() override
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    registry().indices.erase(this);
  }

  HdSceneIndexPrim GetPrim(const SdfPath &path) const override
  {
    HdSceneIndexPrim prim;
    const bool ownPrim = path.HasPrefix(silica_root());
    if (ownPrim) {
      const HdSceneIndexBaseRefPtr scene = _SilicaScene();
      prim = scene ? scene->GetPrim(path) : HdSceneIndexPrim();
    }
    else {
      const HdSceneIndexBaseRefPtr input = _GetInputSceneIndex();
      prim = input ? input->GetPrim(path) : HdSceneIndexPrim();
    }
    if (prim.dataSource && prim.primType == HdPrimTypeTokens->material && !ownPrim) {
      return _WithMaterial(path, prim);
    }
    if (prim.dataSource && HdPrimTypeIsGprim(prim.primType)) {
      return _WithObject(path, prim);
    }
    if (!prim.dataSource || !(is_light(prim.primType) || prim.primType == HdPrimTypeTokens->camera)) {
      return prim;
    }
    PrimOverride light;
    {
      const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
      const auto found = registry().prims.find(path);
      if (found == registry().prims.end()) {
        return prim;
      }
      light = found->second;
    }
    // A light's values on a light, a camera's on a camera (a path reused by another kind of prim
    // after a scene change keeps MayaHydra's values until Python pushes again).
    const bool camera = prim.primType == HdPrimTypeTokens->camera;
    if (light.container != (camera ? HdCameraSchemaTokens->camera : HdLightSchemaTokens->light)) {
      return prim;
    }
    TfTokenVector names;
    std::vector<HdDataSourceBaseHandle> values;
    if (!light.params.empty() || !light.lightLink.IsEmpty() || !light.shadowLink.IsEmpty()) {
      if (!light.lightLink.IsEmpty()) {
        light.params.emplace_back(HdTokens->lightLink, VtValue(light.lightLink));
      }
      if (!light.shadowLink.IsEmpty()) {
        light.params.emplace_back(HdTokens->shadowLink, VtValue(light.shadowLink));
      }
      HdContainerDataSourceHandle input = HdContainerDataSource::Cast(prim.dataSource->Get(light.container));
      names.push_back(light.container);
      values.push_back(HdOverlayContainerDataSource::New(params_container(light.params), input));
    }
    if (!light.primvars.empty()) {
      HdContainerDataSourceHandle input = HdContainerDataSource::Cast(
          prim.dataSource->Get(HdPrimvarsSchemaTokens->primvars));
      names.push_back(HdPrimvarsSchemaTokens->primvars);
      values.push_back(HdOverlayContainerDataSource::New(primvars_container(light.primvars), input));
    }
    if (light.stripScale) {
      HdXformSchema xform = HdXformSchema::GetFromParent(prim.dataSource);
      if (HdMatrixDataSourceHandle matrix = xform.GetMatrix()) {
        names.push_back(HdXformSchemaTokens->xform);
        values.push_back(HdOverlayContainerDataSource::New(
            HdRetainedContainerDataSource::New(HdXformSchemaTokens->matrix, StrippedXform::New(matrix, camera)),
            xform.GetContainer()));
      }
    }
    if (!names.empty()) {
      prim.dataSource = HdOverlayContainerDataSource::New(
          HdRetainedContainerDataSource::New(names.size(), names.data(), values.data()), prim.dataSource);
    }
    return prim;
  }

  SdfPathVector GetChildPrimPaths(const SdfPath &path) const override
  {
    if (path.HasPrefix(silica_root())) {
      const HdSceneIndexBaseRefPtr scene = _SilicaScene();
      return scene ? scene->GetChildPrimPaths(path) : SdfPathVector();
    }
    SdfPathVector children = _GetInputSceneIndex()->GetChildPrimPaths(path);
    if (path.IsAbsoluteRootPath()) {
      const HdSceneIndexBaseRefPtr scene = _SilicaScene();
      if (scene && scene->GetPrim(silica_root()).dataSource) {
        children.push_back(silica_root());
      }
    }
    return children;
  }

  // The stage's notices for Moldavite's own prims (StageForwarder).
  void ForwardAdded(const HdSceneIndexObserver::AddedPrimEntries &entries)
  {
    _SendPrimsAdded(entries);
  }
  void ForwardRemoved(const HdSceneIndexObserver::RemovedPrimEntries &entries)
  {
    _SendPrimsRemoved(entries);
  }
  void ForwardDirtied(const HdSceneIndexObserver::DirtiedPrimEntries &entries)
  {
    _SendPrimsDirtied(entries);
  }

  // Tell what reads these prims (hdCycles) that their overridden values changed. For a material,
  // the meshes bound to it get their primvars read again too: hdCycles creates a mesh's UV
  // attribute only when its material needs one, and does not look again when just the material
  // changes.
  void Dirty(const SdfPathVector &paths)
  {
    HdSceneIndexObserver::DirtiedPrimEntries entries;
    const HdDataSourceLocatorSet locators{HdLightSchema::GetDefaultLocator(), HdPrimvarsSchema::GetDefaultLocator(),
                                          HdXformSchema::GetDefaultLocator(), HdMaterialSchema::GetDefaultLocator(),
                                          HdCameraSchema::GetDefaultLocator()};
    const HdDataSourceLocatorSet meshLocators{HdPrimvarsSchema::GetDefaultLocator()};
    std::set<SdfPath> meshes;
    {
      const std::lock_guard<std::mutex> lock(_bindingsMutex);
      for (const SdfPath &path : paths) {
        const auto found = _meshesByMaterial.find(path);
        if (found != _meshesByMaterial.end()) {
          meshes.insert(found->second.begin(), found->second.end());
        }
      }
    }
    for (const SdfPath &path : paths) {
      entries.emplace_back(path, locators);
    }
    for (const SdfPath &mesh : meshes) {
      if (!hidden_from_every_ray(mesh.GetParentPath())) {
        entries.emplace_back(mesh, meshLocators);
      }
    }
    if (!entries.empty()) {
      _SendPrimsDirtied(entries);
    }
  }

  // A shape whose items Moldavite's flags hide from every ray (the viewport draws Moldavite's displaced
  // copy instead): its UVs are never seen, and dirtying its primvars made Cycles upload the whole
  // scene's attributes again on each edit of its material.
  static bool hidden_from_every_ray(const SdfPath &shape)
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    const auto found = registry().objects.find(shape);
    return found != registry().objects.end() && all_rays_off(found->second);
  }

 protected:
  explicit SilicaSceneIndex(const HdsiPrimTypeAndPathPruningSceneIndexRefPtr &input)
      : HdSingleInputFilteringSceneIndexBase(input), _domePruner(input)
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    registry().indices.insert(this);
  }

  void _PrimsAdded(const HdSceneIndexBase &, const HdSceneIndexObserver::AddedPrimEntries &entries) override
  {
    for (const auto &entry : entries) {
      if (entry.primType == HdPrimTypeTokens->mesh) {
        _TrackBinding(entry.primPath);
      }
    }
    _SendPrimsAdded(entries);
    _AnnounceSilicaPrims();
  }

  // Moldavite's prims that were on the stage before this index existed (MayaHydra makes a new one
  // when a panel comes back to Cycles): its observers only hear of prims through notices, so
  // they are announced once MayaHydra starts adding its own, and again after MayaHydra removes an
  // ancestor of them (a whole-scene removal takes them out downstream too).
  void _AnnounceSilicaPrims()
  {
    if (_silicaAnnounced.exchange(true)) {
      return;
    }
    const HdSceneIndexObserver::AddedPrimEntries added = silica_subtree(_SilicaScene());
    if (!added.empty()) {
      _SendPrimsAdded(added);
    }
  }

 private:
  const HdsiPrimTypeAndPathPruningSceneIndexRefPtr _domePruner;

  // The material a mesh is bound to (MayaHydra's render items carry one binding).
  void _TrackBinding(const SdfPath &mesh)
  {
    SdfPath material;
    const HdSceneIndexPrim prim = _GetInputSceneIndex()->GetPrim(mesh);
    if (prim.dataSource) {
      if (HdPathDataSourceHandle path = HdMaterialBindingsSchema::GetFromParent(prim.dataSource)
                                            .GetMaterialBinding()
                                            .GetPath())
      {
        material = path->GetTypedValue(0.0f);
      }
    }
    const std::lock_guard<std::mutex> lock(_bindingsMutex);
    _ForgetBinding(mesh);
    if (!material.IsEmpty()) {
      _meshesByMaterial[material].insert(mesh);
      _materialOfMesh[mesh] = material;
    }
  }

  // Under _bindingsMutex.
  void _ForgetBinding(const SdfPath &mesh)
  {
    const auto found = _materialOfMesh.find(mesh);
    if (found != _materialOfMesh.end()) {
      _meshesByMaterial[found->second].erase(mesh);
      _materialOfMesh.erase(found);
    }
  }

  static HdSceneIndexBaseRefPtr _SilicaScene()
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    return registry().silicaScene;
  }

  std::mutex _bindingsMutex;
  std::map<SdfPath, std::set<SdfPath>> _meshesByMaterial;
  std::map<SdfPath, SdfPath> _materialOfMesh;
  std::atomic<bool> _silicaAnnounced{false};

  // Moldavite's flags and mesh light material over a render item of an overridden shape.
  static HdSceneIndexPrim _WithObject(const SdfPath &path, HdSceneIndexPrim prim)
  {
    ObjectOverride object;
    {
      const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
      if (registry().objects.empty()) {
        return prim;
      }
      auto found = registry().objects.find(path);
      if (found == registry().objects.end() && !path.HasPrefix(silica_root())) {
        found = registry().objects.find(path.GetParentPath());
      }
      if (found == registry().objects.end()) {
        return prim;
      }
      object = found->second;
    }
    TfTokenVector names;
    std::vector<HdDataSourceBaseHandle> values;
    if (!object.primvars.empty()) {
      names.push_back(HdPrimvarsSchemaTokens->primvars);
      values.push_back(HdOverlayContainerDataSource::New(
          primvars_container(object.primvars),
          HdContainerDataSource::Cast(prim.dataSource->Get(HdPrimvarsSchemaTokens->primvars))));
    }
    if (!object.material.IsEmpty()) {
      const HdDataSourceBaseHandle binding = HdMaterialBindingSchema::Builder()
                                                 .SetPath(HdRetainedTypedSampledDataSource<SdfPath>::New(object.material))
                                                 .Build();
      names.push_back(HdMaterialBindingsSchemaTokens->materialBindings);
      values.push_back(HdRetainedContainerDataSource::New(HdMaterialBindingsSchemaTokens->allPurpose, binding));
    }
    if (!object.categories.empty()) {
      const TfToken &name = HdCategoriesSchema::GetSchemaToken();
      names.push_back(name);
      values.push_back(HdOverlayContainerDataSource::New(
          HdCategoriesSchema::BuildRetained(object.categories.size(), object.categories.data(), 0, nullptr),
          HdContainerDataSource::Cast(prim.dataSource->Get(name))));
    }
    if (!object.collections.empty()) {
      TfTokenVector collectionNames;
      std::vector<HdDataSourceBaseHandle> collections;
      for (const auto &[name, expression] : object.collections) {
        collectionNames.push_back(name);
        collections.push_back(HdCollectionSchema::Builder()
                                  .SetMembershipExpression(
                                      HdRetainedTypedSampledDataSource<SdfPathExpression>::New(expression))
                                  .Build());
      }
      const TfToken &name = HdCollectionsSchema::GetSchemaToken();
      names.push_back(name);
      values.push_back(HdOverlayContainerDataSource::New(
          HdCollectionsSchema::BuildRetained(collectionNames.size(), collectionNames.data(), collections.data()),
          HdContainerDataSource::Cast(prim.dataSource->Get(name))));
    }
    if (!names.empty()) {
      prim.dataSource = HdOverlayContainerDataSource::New(
          HdRetainedContainerDataSource::New(names.size(), names.data(), values.data()), prim.dataSource);
    }
    return prim;
  }

 public:
  // The render items of these shapes read what changed again: only the flag primvars that changed
  // (the whole primvars container would make hdCycles rebuild the mesh) and the binding when the
  // mesh light material changed.
  void DirtyObjects(const std::vector<std::pair<SdfPath, HdDataSourceLocatorSet>> &shapes)
  {
    HdSceneIndexObserver::DirtiedPrimEntries entries;
    for (const auto &[shape, locators] : shapes) {
      if (locators.IsEmpty()) {
        continue;
      }
      if (shape.HasPrefix(silica_root()) || HdPrimTypeIsGprim(_GetInputSceneIndex()->GetPrim(shape).primType)) {
        entries.emplace_back(shape, locators);
      }
      if (shape.HasPrefix(silica_root())) {
        continue;
      }
      for (const SdfPath &item : _GetInputSceneIndex()->GetChildPrimPaths(shape)) {
        entries.emplace_back(item, locators);
      }
    }
    if (!entries.empty()) {
      _SendPrimsDirtied(entries);
    }
  }

 private:
  // Moldavite's material container over MayaHydra's (both kept: hdCycles takes the "cycles" network).
  static HdSceneIndexPrim _WithMaterial(const SdfPath &path, HdSceneIndexPrim prim)
  {
    UsdImagingStageSceneIndexRefPtr stage;
    {
      const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
      if (!registry().materialStage || !registry().materials.count(path)) {
        return prim;
      }
      stage = registry().materialStage;
    }
    const HdSceneIndexPrim ours = stage->GetPrim(path);
    if (!ours.dataSource) {
      return prim;
    }
    HdDataSourceBaseHandle material = ours.dataSource->Get(HdMaterialSchemaTokens->material);
    if (!material) {
      return prim;
    }
    prim.dataSource = HdOverlayContainerDataSource::New(
        HdRetainedContainerDataSource::New(HdMaterialSchemaTokens->material, material), prim.dataSource);
    return prim;
  }

 protected:

  void _PrimsRemoved(const HdSceneIndexBase &, const HdSceneIndexObserver::RemovedPrimEntries &entries) override
  {
    {
      const std::lock_guard<std::mutex> lock(_bindingsMutex);
      for (const auto &entry : entries) {  // the prim and everything under it
        for (auto it = _materialOfMesh.lower_bound(entry.primPath);
             it != _materialOfMesh.end() && it->first.HasPrefix(entry.primPath);)
        {
          _meshesByMaterial[it->second].erase(it->first);
          it = _materialOfMesh.erase(it);
        }
      }
    }
    _SendPrimsRemoved(entries);
    for (const auto &entry : entries) {
      if (silica_root().HasPrefix(entry.primPath)) {
        _silicaAnnounced = false;
        _AnnounceSilicaPrims();
        break;
      }
    }
  }

  void _PrimsDirtied(const HdSceneIndexBase &, const HdSceneIndexObserver::DirtiedPrimEntries &entries) override
  {
    // A mesh emitter's lightLink/shadowLink collection locator maps to no legacy rprim dirty bit. In Maya 2027
    // (MayaUSD 0.38, USD 25.11) a live USD proxy edit of the includes also dirties materialBindings, which
    // syncs the mesh (26 Nov 2026, gui_cycles_viewport proxylinks), so the old expression did not stay. Add
    // the categories locator (DirtyCategories) anyway, as the final-frame driver's LinkDirtySceneIndex does, so
    // the mesh re-reads its collections whatever else a notice carries. Lights are left alone.
    static const HdDataSourceLocator lightLink = HdCollectionsSchema::GetDefaultLocator().Append(HdTokens->lightLink);
    static const HdDataSourceLocator shadowLink = HdCollectionsSchema::GetDefaultLocator().Append(HdTokens->shadowLink);
    const HdDataSourceLocator &categories = HdCategoriesSchema::GetDefaultLocator();
    std::unique_ptr<HdSceneIndexObserver::DirtiedPrimEntries> edited;
    for (size_t i = 0; i < entries.size(); ++i) {
      const auto &entry = entries[i];
      if (entry.dirtyLocators.Intersects(HdMaterialBindingsSchema::GetDefaultLocator())) {
        _TrackBinding(entry.primPath);
      }
      if ((entry.dirtyLocators.Intersects(lightLink) || entry.dirtyLocators.Intersects(shadowLink)) &&
          !entry.dirtyLocators.Contains(categories) &&
          _GetInputSceneIndex()->GetPrim(entry.primPath).primType == HdPrimTypeTokens->mesh)
      {
        if (!edited) {
          edited = std::make_unique<HdSceneIndexObserver::DirtiedPrimEntries>(entries);
        }
        (*edited)[i].dirtyLocators.insert(categories);
      }
    }
    _SendPrimsDirtied(edited ? *edited : entries);
  }
};

// The live scene indices are taken under the lock as weak pointers; the notices go out without
// it, so observers (MayaHydra, hdCycles) never run while Moldavite's lock is held, and an index
// destroyed meanwhile is skipped.
void dirty_all(const SdfPathVector &paths)
{
  std::vector<TfWeakPtr<SilicaSceneIndex>> indices;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    for (SilicaSceneIndex *index : registry().indices) {
      indices.emplace_back(index);
    }
  }
  for (const TfWeakPtr<SilicaSceneIndex> &index : indices) {
    if (index) {
      index->Dirty(paths);
    }
  }
}

// What an object override change makes hdCycles read again (DirtyObjects). Changed flags go as
// the visibility locator: the patched hdCycles reads them on a visibility change, and a primvar one
// (DirtyPrimvar) makes it rebuild subdivided and displaced meshes.
HdDataSourceLocatorSet object_locators(const ObjectOverride &before, const ObjectOverride &after)
{
  HdDataSourceLocatorSet locators;
  std::map<TfToken, VtValue> old(before.primvars.begin(), before.primvars.end());
  std::map<TfToken, VtValue> now(after.primvars.begin(), after.primvars.end());
  if (old != now) {
    locators.insert(HdVisibilitySchema::GetDefaultLocator());
    if (all_rays_off(before) && !all_rays_off(after)) {
      // Shown again: its primvars were not re-read for material changes while it was hidden
      // (SilicaSceneIndex::Dirty skips hidden shapes), and a material may need UVs now.
      locators.insert(HdPrimvarsSchema::GetDefaultLocator());
    }
  }
  if (before.material != after.material) {
    locators.insert(HdMaterialBindingsSchema::GetDefaultLocator());
  }
  if (before.categories != after.categories) {
    locators.insert(HdCategoriesSchema::GetDefaultLocator());
  }
  for (const TfToken &name : {HdTokens->lightLink, HdTokens->shadowLink}) {
    const auto old = before.collections.find(name);
    const auto now = after.collections.find(name);
    if (old == before.collections.end() ? now != after.collections.end() :
        now == after.collections.end() || old->second != now->second) {
      locators.insert(HdCollectionsSchema::GetDefaultLocator().Append(name));
      // Legacy Hydra has no collection dirty bit. hdCycles re-reads mesh links on DirtyCategories.
      locators.insert(HdCategoriesSchema::GetDefaultLocator());
    }
  }
  return locators;
}

void dirty_objects_all(const std::vector<std::pair<SdfPath, HdDataSourceLocatorSet>> &shapes)
{
  std::vector<TfWeakPtr<SilicaSceneIndex>> indices;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    for (SilicaSceneIndex *index : registry().indices) {
      indices.emplace_back(index);
    }
  }
  for (const TfWeakPtr<SilicaSceneIndex> &index : indices) {
    if (index) {
      index->DirtyObjects(shapes);
    }
  }
}

std::vector<TfWeakPtr<SilicaSceneIndex>> live_indices()
{
  std::vector<TfWeakPtr<SilicaSceneIndex>> indices;
  const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
  for (SilicaSceneIndex *index : registry().indices) {
    indices.emplace_back(index);
  }
  return indices;
}

HdDataSourceLocatorSet light_link_locators(const PrimOverride &before, const PrimOverride &after)
{
  HdDataSourceLocatorSet locators;
  if (before.lightLink != after.lightLink) {
    locators.insert(HdLightSchema::GetDefaultLocator().Append(HdTokens->lightLink));
  }
  if (before.shadowLink != after.shadowLink) {
    locators.insert(HdLightSchema::GetDefaultLocator().Append(HdTokens->shadowLink));
  }
  return locators;
}

void dirty_links(const HdSceneIndexObserver::DirtiedPrimEntries &entries)
{
  if (!entries.empty()) {
    for (const auto &index : live_indices()) {
      if (index) {
        index->ForwardDirtied(entries);
      }
    }
  }
}

void dirty_prim(const SdfPath &path, const PrimOverride &before, const PrimOverride &after)
{
  if (before.params != after.params || before.primvars != after.primvars ||
      before.stripScale != after.stripScale) {
    dirty_all({path});
    return;
  }
  const HdDataSourceLocatorSet locators = light_link_locators(before, after);
  if (!locators.IsEmpty()) {
    dirty_links({{path, locators}});
  }
}

// Passes the stage scene index's notices for /SilicaViewport on to every live Moldavite index (the
// rest of the stage, Moldavite's material networks, is told about with silica_hd_update_materials).
// Notices arrive from ApplyPendingUpdates, which the C functions call outside the registry lock.
class StageForwarder : public HdSceneIndexObserver {
 public:
  void PrimsAdded(const HdSceneIndexBase &, const AddedPrimEntries &entries) override
  {
    AddedPrimEntries ours;
    for (const auto &entry : entries) {
      if (entry.primPath.HasPrefix(silica_root())) {
        ours.push_back(entry);
      }
    }
    if (!ours.empty()) {
      for (const auto &index : live_indices()) {
        if (index) {
          index->ForwardAdded(ours);
        }
      }
    }
  }

  void PrimsRemoved(const HdSceneIndexBase &, const RemovedPrimEntries &entries) override
  {
    RemovedPrimEntries ours;
    for (const auto &entry : entries) {
      if (entry.primPath.HasPrefix(silica_root())) {
        ours.push_back(entry);
      }
      else if (silica_root().HasPrefix(entry.primPath)) {  // an ancestor went: the whole subtree
        ours.emplace_back(silica_root());
      }
    }
    if (!ours.empty()) {
      for (const auto &index : live_indices()) {
        if (index) {
          index->ForwardRemoved(ours);
        }
      }
    }
  }

  void PrimsDirtied(const HdSceneIndexBase &, const DirtiedPrimEntries &entries) override
  {
    DirtiedPrimEntries ours;
    static const SdfPath dome = silica_root().AppendChild(TfToken("dome"));
    for (const auto &entry : entries) {
      if (entry.primPath.HasPrefix(silica_root())) {
        ours.push_back(entry);
        if (entry.primPath == dome) {
          // hdCycles reads the viewport camera-visibility primvar as a light parameter.
          ours.back().dirtyLocators.insert(HdLightSchema::GetDefaultLocator());
        }
      }
    }
    if (!ours.empty()) {
      for (const auto &index : live_indices()) {
        if (index) {
          index->ForwardDirtied(ours);
        }
      }
    }
  }

  void PrimsRenamed(const HdSceneIndexBase &sender, const RenamedPrimEntries &entries) override
  {
    ConvertPrimsRenamedToRemovedAndAdded(sender, entries, this);
  }
};

// Added notices for Moldavite's prims on a stage scene index (a stage that replaces another).
HdSceneIndexObserver::AddedPrimEntries silica_subtree(const HdSceneIndexBaseRefPtr &stage)
{
  HdSceneIndexObserver::AddedPrimEntries entries;
  if (!stage || !stage->GetPrim(silica_root()).dataSource) {
    return entries;
  }
  std::vector<SdfPath> todo{silica_root()};
  while (!todo.empty()) {
    const SdfPath path = todo.back();
    todo.pop_back();
    entries.emplace_back(path, stage->GetPrim(path).primType);
    for (const SdfPath &child : stage->GetChildPrimPaths(path)) {
      todo.push_back(child);
    }
  }
  return entries;
}

}  // namespace

// --------------------------------------------------------------------------- viewport redraw
//
// MayaHydra 0.8.3 redraws a viewport that has not converged from a timer: MtohRenderOverride
// registers MTimerMessage::addTimerCallback(1/10 s) and its callback runs "refresh -f" on idle
// until the render pass converges (hardcoded; no setting). A new Cycles image therefore waited up
// to 0.1 s before Maya drew it. The patched hdCycles calls HdCyclesSetImageCallback's callback on
// its output thread right after an image is in the Hydra render buffers (and after the final one
// marks them converged); this library then queues one M3dView::scheduleRefreshAllViews on Maya's
// main thread through GCD's main queue (thread safe; Maya's event loop drains it). Images that
// arrive before that refresh runs share it, and nothing is queued while no image arrives
// (converged or idle), so Maya does no extra work then. Maya's refresh is looked up at run time:
// this library links no Maya library.
namespace {

using ImageCallback = void (*)(void *);
using SetImageCallback = void (*)(ImageCallback, void *);
// static MStatus M3dView::scheduleRefreshAllViews() in Maya 2027's OpenMayaUI (API namespace
// OpenMaya20270000). It returns MStatus by value, which is not trivially copyable: on arm64 the
// caller passes a result buffer (x8), so the pointer must carry the real return type (a void
// declaration let Maya write the status through a stray x8 and crashed with SIGBUS).
using RefreshAllViews = MStatus (*)();
constexpr const char *kRefreshAllViews = "_ZN8Autodesk4Maya16OpenMaya202700007M3dView23scheduleRefreshAllViewsEv";

struct Redraw {
  // SILICA_VIEWPORT_EVENT_REDRAW=0 leaves only MayaHydra's timer (measurements).
  std::atomic<bool> enabled{TfGetenv("SILICA_VIEWPORT_EVENT_REDRAW", "1") != "0"};
  std::atomic<bool> pending{false};
  std::atomic<RefreshAllViews> refresh{nullptr};
  std::atomic<std::uint64_t> images{0};
  std::atomic<std::uint64_t> refreshes{0};
  std::atomic<int> state{-1};  // 0 hooked, -1 hdCycles' hook not found, -2 Maya's refresh not found
  std::mutex mutex;
};

Redraw &redraw()
{
  static Redraw *instance = new Redraw();  // never destroyed: hdCycles may call back at exit
  return *instance;
}

// Maya's refresh, on the calling (main) thread. Returns Maya's status code (0 success), or -1
// when Maya's refresh was not found.
int refresh_views()
{
  Redraw &r = redraw();
  const RefreshAllViews refresh = r.refresh.load(std::memory_order_acquire);
  if (!refresh) {
    return -1;
  }
  const MStatus status = refresh();
  r.refreshes.fetch_add(1, std::memory_order_relaxed);
  return int(status.statusCode());
}

void refresh_on_main(void *)
{
  Redraw &r = redraw();
  r.pending.store(false, std::memory_order_release);  // an image after this queues a new refresh
  if (r.enabled.load(std::memory_order_acquire)) {
    refresh_views();
  }
}

void on_image(void *)  // hdCycles' output thread
{
  Redraw &r = redraw();
  r.images.fetch_add(1, std::memory_order_relaxed);
  if (!r.enabled.load(std::memory_order_acquire) || !r.refresh.load(std::memory_order_acquire)) {
    return;
  }
  if (r.pending.exchange(true, std::memory_order_acq_rel)) {
    return;  // a refresh is already queued; it draws this image too
  }
#ifdef __APPLE__
  dispatch_async_f(dispatch_get_main_queue(), nullptr, &refresh_on_main);
#else
  r.pending.store(false, std::memory_order_release);
#endif
}

// Registers on_image with hdCycles once both ends are there (hdCycles loads with the Cycles
// render delegate, so this runs again when a Cycles scene index is made). Returns the state.
int hook_images()
{
  Redraw &r = redraw();
  const std::lock_guard<std::mutex> lock(r.mutex);
  if (r.state.load() == 0) {
    return 0;
  }
  const auto refresh = reinterpret_cast<RefreshAllViews>(dlsym(RTLD_DEFAULT, kRefreshAllViews));
  if (refresh) {
    r.refresh.store(refresh, std::memory_order_release);
  }
  const auto set = reinterpret_cast<SetImageCallback>(dlsym(RTLD_DEFAULT, "HdCyclesSetImageCallback"));
  if (!set) {
    r.state.store(-1);
  }
  else if (!refresh) {
    r.state.store(-2);
  }
  else {
    set(&on_image, nullptr);
    r.state.store(0);
  }
  return r.state.load();
}

}  // namespace

class SilicaSceneIndexPlugin : public HdSceneIndexPlugin {
 public:
  SilicaSceneIndexPlugin() = default;

 protected:
  HdSceneIndexBaseRefPtr _AppendSceneIndex(const HdSceneIndexBaseRefPtr &inputScene,
                                           const HdContainerDataSourceHandle &) override
  {
    hook_images();
    const HdDataSourceBaseHandle to_mesh = HdRetainedTypedSampledDataSource<TfToken>::New(
        HdsiImplicitSurfaceSceneIndexTokens->toMesh);
    const HdSceneIndexBaseRefPtr meshed = HdsiImplicitSurfaceSceneIndex::New(
        inputScene,
        HdRetainedContainerDataSource::New(HdPrimTypeTokens->sphere, to_mesh, HdPrimTypeTokens->cube, to_mesh,
                                           HdPrimTypeTokens->cone, to_mesh, HdPrimTypeTokens->cylinder, to_mesh,
                                           HdPrimTypeTokens->capsule, to_mesh, HdPrimTypeTokens->plane, to_mesh));
    return SilicaSceneIndex::New(meshed);
  }
};

TF_REGISTRY_FUNCTION(TfType)
{
  HdSceneIndexPluginRegistry::Define<SilicaSceneIndexPlugin>();
}

TF_REGISTRY_FUNCTION(HdSceneIndexPlugin)
{
  HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
      "Cycles", TfToken("SilicaSceneIndexPlugin"), nullptr, 0, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
}

// --------------------------------------------------------------------------- C API (ctypes)

extern "C" {

// Bumped when the functions below change.
__attribute__((visibility("default"))) int silica_hd_api_version()
{
  return 9;
}

// Viewport redraw on each new Cycles image (on unless SILICA_VIEWPORT_EVENT_REDRAW=0): enabled 1
// on, 0 off (MayaHydra's own 0.1 s timer only; measurements). Returns the hook state: 0 hooked, -1 hdCycles without
// HdCyclesSetImageCallback (not loaded yet, or not the patched one; hooked later when a Cycles
// scene index is made), -2 Maya's M3dView::scheduleRefreshAllViews not found.
__attribute__((visibility("default"))) int silica_hd_set_redraw(int enabled)
{
  redraw().enabled.store(enabled != 0, std::memory_order_release);
  return hook_images();
}

// Tests: Maya's viewport refresh as the redraw calls it, right now on the calling thread (call it
// from Maya's main thread only). Returns Maya's status code (0 success; batch Maya has no view and
// fails cleanly), -1 when Maya's refresh was not found.
__attribute__((visibility("default"))) int silica_hd_redraw_now()
{
  hook_images();
  return refresh_views();
}

// Viewport redraw counters since the library was loaded: which 0 images hdCycles handed to Hydra,
// 1 refreshes run on the main thread, 2 the hook state (as silica_hd_set_redraw), 3 enabled.
__attribute__((visibility("default"))) long long silica_hd_redraw_stats(int which)
{
  const Redraw &r = redraw();
  switch (which) {
    case 0:
      return static_cast<long long>(r.images.load());
    case 1:
      return static_cast<long long>(r.refreshes.load());
    case 2:
      return r.state.load();
    default:
      return r.enabled.load() ? 1 : 0;
  }
}

}  // extern "C"

namespace {

// silica_hd_set_light / silica_hd_set_camera: json {"params": {...}, "primvars": {...},
// "strip_scale": bool} laid over the prim's container.
int set_prim(const char *path, const char *json, const TfToken &container)
{
  JsParseError error;
  const JsValue root = JsParseString(json ? json : "", &error);
  if (!root.IsObject()) {
    return -1;
  }
  const JsObject &object = root.GetJsObject();
  PrimOverride light;
  light.container = container;
  const auto params = object.find("params");
  if (params != object.end() && params->second.IsObject()) {
    light.params = to_values(params->second.GetJsObject());
  }
  const auto primvars = object.find("primvars");
  if (primvars != object.end() && primvars->second.IsObject()) {
    light.primvars = to_values(primvars->second.GetJsObject());
  }
  const auto strip = object.find("strip_scale");
  light.stripScale = strip != object.end() && strip->second.IsBool() && strip->second.GetBool();
  if (container == HdLightSchemaTokens->light) {
    const auto lightLink = object.find("lightLink");
    const auto shadowLink = object.find("shadowLink");
    if (lightLink != object.end() && lightLink->second.IsString()) {
      light.lightLink = TfToken(lightLink->second.GetString());
    }
    if (shadowLink != object.end() && shadowLink->second.IsString()) {
      light.shadowLink = TfToken(shadowLink->second.GetString());
    }
  }
  const SdfPath prim(path ? path : "");
  if (prim.IsEmpty()) {
    return -1;
  }
  PrimOverride before;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    before = std::exchange(registry().prims[prim], light);
    ++registry().version;
  }
  dirty_prim(prim, before, light);
  return 0;
}

}  // namespace

extern "C" {

// Override a MayaHydra or /SilicaViewport light. json: {"params": {...}, "primvars": {...},
// "strip_scale": bool, "lightLink": token, "shadowLink": token}. Omitted links are unrestricted.
__attribute__((visibility("default"))) int silica_hd_set_light(const char *path, const char *json)
{
  return set_prim(path, json, HdLightSchemaTokens->light);
}

// Override the camera at a MayaHydra prim path: json {"params": {...}, "strip_scale": bool}.
// Its "camera" container takes focal length, apertures, offsets, focus and clipping in scene units.
// Returns 0 on success, -1 when json is not an object or path is empty.
__attribute__((visibility("default"))) int silica_hd_set_camera(const char *path, const char *json)
{
  return set_prim(path, json, HdCameraSchemaTokens->camera);
}

// Override a MayaHydra shape's render items or an exact /SilicaViewport geometry path.
// json: {"primvars": {...}, "material": path, "categories": [token, ...],
// "collections": {"lightLink": expression, "shadowLink": expression}}. An empty expression
// includes nothing. An omitted collection is unrestricted.
__attribute__((visibility("default"))) int silica_hd_set_object(const char *path, const char *json)
{
  JsParseError error;
  const JsValue root = JsParseString(json ? json : "", &error);
  const SdfPath shape(path ? path : "");
  if (!root.IsObject() || shape.IsEmpty()) {
    return -1;
  }
  const JsObject &object = root.GetJsObject();
  ObjectOverride values;
  const auto primvars = object.find("primvars");
  if (primvars != object.end() && primvars->second.IsObject()) {
    values.primvars = to_values(primvars->second.GetJsObject());
  }
  const auto material = object.find("material");
  if (material != object.end() && material->second.IsString() && !material->second.GetString().empty()) {
    values.material = SdfPath(material->second.GetString());
  }
  const auto categories = object.find("categories");
  if (categories != object.end() && categories->second.IsArray()) {
    for (const JsValue &category : categories->second.GetJsArray()) {
      if (category.IsString() && !category.GetString().empty()) {
        values.categories.emplace_back(category.GetString());
      }
    }
  }
  const auto collections = object.find("collections");
  if (collections != object.end() && collections->second.IsObject()) {
    const JsObject &expressions = collections->second.GetJsObject();
    for (const TfToken &name : {HdTokens->lightLink, HdTokens->shadowLink}) {
      const auto expression = expressions.find(name.GetString());
      if (expression != expressions.end() && expression->second.IsString()) {
        const std::string &value = expression->second.GetString();
        SdfPathExpression parsed = value.empty() ? SdfPathExpression::Nothing() : SdfPathExpression(value);
        if (!parsed.GetParseError().empty()) {
          return -1;
        }
        values.collections.emplace(name, std::move(parsed));
      }
    }
  }
  HdDataSourceLocatorSet locators;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    const auto found = registry().objects.find(shape);
    locators = object_locators(found != registry().objects.end() ? found->second : ObjectOverride(), values);
    registry().objects[shape] = values;
    ++registry().version;
  }
  dirty_objects_all({{shape, locators}});
  return 0;
}

// Stop overriding the light, camera or mesh shape at path (MayaHydra's own values come back).
__attribute__((visibility("default"))) void silica_hd_remove(const char *path)
{
  const SdfPath prim(path ? path : "");
  PrimOverride before;
  HdDataSourceLocatorSet locators;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    auto old = registry().prims.extract(prim);
    if (!old.empty()) {
      before = std::move(old.mapped());
    }
    const auto found = registry().objects.find(prim);
    if (found != registry().objects.end()) {
      locators = object_locators(found->second, ObjectOverride());
      registry().objects.erase(found);
    }
    ++registry().version;
  }
  dirty_prim(prim, before, PrimOverride());
  if (!locators.IsEmpty()) {
    dirty_objects_all({{prim, locators}});
  }
}

// Hide MayaHydra dome sprims while Python manages the final export's dome selection.
__attribute__((visibility("default"))) void silica_hd_prune_native_domes(int enabled)
{
  const bool prune = enabled != 0;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    if (registry().pruneNativeDomes == prune) {
      return;
    }
    registry().pruneNativeDomes = prune;
  }
  for (const auto &index : live_indices()) {
    if (index) {
      index->PruneNativeDomes(prune);
    }
  }
}

// Stop overriding everything (lights, cameras, materials and objects).
__attribute__((visibility("default"))) void silica_hd_clear()
{
  SdfPathVector paths;
  HdSceneIndexObserver::DirtiedPrimEntries links;
  std::vector<std::pair<SdfPath, HdDataSourceLocatorSet>> shapes;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    for (const auto &[path, values] : registry().prims) {
      if (!values.params.empty() || !values.primvars.empty() || values.stripScale) {
        paths.push_back(path);
      }
      else {
        const HdDataSourceLocatorSet locators = light_link_locators(values, PrimOverride());
        if (!locators.IsEmpty()) {
          links.emplace_back(path, locators);
        }
      }
    }
    for (const auto &item : registry().objects) {
      shapes.emplace_back(item.first, object_locators(item.second, ObjectOverride()));
    }
    paths.insert(paths.end(), registry().materials.begin(), registry().materials.end());
    registry().prims.clear();
    registry().objects.clear();
    registry().materials.clear();
    ++registry().version;
  }
  dirty_all(paths);
  dirty_links(links);
  dirty_objects_all(shapes);
  silica_hd_prune_native_domes(0);
}

// The stage Moldavite's material networks are on (an id from the UsdUtils stage cache; -1 or a
// stage not in the cache: none). Returns 0, or -1 when the id is not in the cache.
__attribute__((visibility("default"))) int silica_hd_set_material_stage(long id)
{
  UsdStageRefPtr stage;
  if (id >= 0) {
    stage = UsdUtilsStageCache::Get().Find(UsdStageCache::Id::FromLongInt(id));
  }
  SdfPathVector paths;
  bool hadSilicaPrims = false;
  HdSceneIndexBaseRefPtr next;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    const HdSceneIndexBaseRefPtr previous = registry().silicaScene;
    hadSilicaPrims = previous && previous->GetPrim(silica_root()).dataSource;
    if (previous && registry().forwarder) {
      previous->RemoveObserver(HdSceneIndexObserverPtr(registry().forwarder));
    }
    UsdImagingStageSceneIndexRefPtr stageIndex;
    if (stage) {
      stageIndex = UsdImagingStageSceneIndex::New();
      stageIndex->SetStage(stage);
      next = UsdImagingMaterialBindingsResolvingSceneIndex::New(stageIndex, nullptr);
      if (!registry().forwarder) {
        registry().forwarder = new StageForwarder();
      }
      next->AddObserver(HdSceneIndexObserverPtr(registry().forwarder));
    }
    registry().materialStage = stageIndex;
    registry().silicaScene = next;
    paths.assign(registry().materials.begin(), registry().materials.end());
    ++registry().version;
  }
  dirty_all(paths);
  // Moldavite's own prims: the old stage's go, the new stage's come (outside the lock, like dirty_all).
  const HdSceneIndexObserver::AddedPrimEntries added = silica_subtree(next);
  for (const auto &index : live_indices()) {
    if (!index) {
      continue;
    }
    if (hadSilicaPrims) {
      index->ForwardRemoved({HdSceneIndexObserver::RemovedPrimEntry(silica_root())});
    }
    if (!added.empty()) {
      index->ForwardAdded(added);
    }
  }
  return (id < 0 || stage) ? 0 : -1;
}

// After Python changed the stage: the material paths Moldavite now overrides (json array) and the
// ones whose networks changed (json array). Paths that stop or start being overridden are
// dirtied too. Returns 0, or -1 when either is not a json array of strings.
__attribute__((visibility("default"))) int silica_hd_update_materials(const char *all_json, const char *changed_json)
{
  auto parse = [](const char *json, std::set<SdfPath> *out) {
    JsParseError error;
    const JsValue value = JsParseString(json ? json : "", &error);
    if (!value.IsArray()) {
      return false;
    }
    for (const JsValue &item : value.GetJsArray()) {
      if (!item.IsString()) {
        return false;
      }
      out->insert(SdfPath(item.GetString()));
    }
    return true;
  };
  std::set<SdfPath> all, changed;
  if (!parse(all_json, &all) || !parse(changed_json, &changed)) {
    return -1;
  }
  UsdImagingStageSceneIndexRefPtr stage;
  SdfPathVector dirty(changed.begin(), changed.end());
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    for (const SdfPath &path : registry().materials) {
      if (!all.count(path)) {
        dirty.push_back(path);
      }
    }
    for (const SdfPath &path : all) {
      if (!registry().materials.count(path)) {
        dirty.push_back(path);
      }
    }
    registry().materials = all;
    stage = registry().materialStage;
    ++registry().version;
  }
  if (stage) {  // outside the lock: it sends the notices for Moldavite's own prims (StageForwarder)
    stage->ApplyPendingUpdates();
  }
  dirty_all(dirty);
  return 0;
}

// After Python changed Moldavite's own prims (/SilicaViewport) on the stage: the stage scene index
// reads the changes and the live indices pass its notices on. Returns 0, or -1 without a stage.
__attribute__((visibility("default"))) int silica_hd_apply_stage()
{
  UsdImagingStageSceneIndexRefPtr stage;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    stage = registry().materialStage;
    ++registry().version;
  }
  if (!stage) {
    return -1;
  }
  stage->ApplyPendingUpdates();
  return 0;
}

// How many overrides there are (0 lights, 2 materials, 3 cameras, 5 objects), how many scene
// indices use them (1) and how many of Moldavite's own prims there are (4).
__attribute__((visibility("default"))) int silica_hd_count(int what)
{
  const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
  if (what == 2) {
    return int(registry().materials.size());
  }
  if (what == 5) {
    return int(registry().objects.size());
  }
  if (what == 4) {  // Moldavite's own prims on the stage (the /SilicaViewport subtree, the root too)
    return int(silica_subtree(registry().silicaScene).size());
  }
  if (what == 0 || what == 3) {
    const TfToken &container = what == 0 ? HdLightSchemaTokens->light : HdCameraSchemaTokens->camera;
    int count = 0;
    for (const auto &item : registry().prims) {
      count += item.second.container == container;
    }
    return count;
  }
  return int(registry().indices.size());
}

// Debugging: how a prim reaches hdCycles. which 0: the prim after Moldavite's overrides, 1: as
// MayaHydra gives it ("<type>\n" and the data sources); 2: the prims under path ("<path> <type>"
// per line, depth first, at most 5000); 3: this library's registry, image path and live scene
// indices (to tell two loaded copies apart); 4: the prim's motion samples (transform, points). Writes at most size - 1 bytes and a NUL to buffer;
// returns the full length (call again with a larger buffer), or -1 when no scene index is live
// (which 0-2).
__attribute__((visibility("default"))) int silica_hd_describe(const char *path, int which, char *buffer, int size)
{
  TfWeakPtr<SilicaSceneIndex> index;
  std::ostringstream debug;
  {
    const std::lock_guard<std::recursive_mutex> lock(registry().mutex);
    if (!registry().indices.empty()) {
      index = TfWeakPtr<SilicaSceneIndex>(*registry().indices.begin());
    }
    Dl_info info{};
    dladdr(reinterpret_cast<void *>(&registry), &info);
    debug << "registry " << &registry() << " image " << (info.dli_fname ? info.dli_fname : "?") << " base "
          << info.dli_fbase << " indices";
    for (SilicaSceneIndex *i : registry().indices) {
      debug << " " << i;
    }
    debug << " prims " << registry().prims.size() << "\n";
  }
  if (which == 3) {
    const std::string text = debug.str();
    if (buffer && size > 0) {
      const size_t n = std::min(text.size(), size_t(size - 1));
      text.copy(buffer, n);
      buffer[n] = '\0';
    }
    return int(text.size());
  }
  if (!index) {
    return -1;
  }
  const SdfPath root(path && *path ? path : "/");
  std::ostringstream out;
  if (which == 2) {
    std::vector<SdfPath> todo{root};
    int listed = 0;
    while (!todo.empty() && listed < 5000) {
      const SdfPath current = todo.back();
      todo.pop_back();
      out << current.GetString() << " " << index->GetPrim(current).primType.GetString() << "\n";
      ++listed;
      SdfPathVector children = index->GetChildPrimPaths(current);
      todo.insert(todo.end(), children.rbegin(), children.rend());
    }
  }
  else if (which == 4) {
    /* Motion samples as the prim gives them over shutter offsets [-1, 1] (the transform's
     * translation and the first point at each contributing time, and at 0.25 / 0.5). */
    const HdSceneIndexPrim prim = index->GetPrim(root);
    if (auto matrix = HdXformSchema::GetFromParent(prim.dataSource).GetMatrix()) {
      std::vector<float> times;
      const bool sampled = matrix->GetContributingSampleTimesForInterval(-1.0f, 1.0f, &times);
      out << "xform sampled " << sampled << " times";
      for (const float t : times) {
        out << " " << t;
      }
      out << "\n";
      for (const float t : {0.0f, 0.25f, 0.5f}) {
        out << "xform t " << t << " translate " << matrix->GetTypedValue(t).ExtractTranslation() << "\n";
      }
    }
    const HdPrimvarsSchema primvars = HdPrimvarsSchema::GetFromParent(prim.dataSource);
    if (auto points = primvars.GetPrimvar(HdTokens->points).GetPrimvarValue()) {
      std::vector<float> times;
      const bool sampled = points->GetContributingSampleTimesForInterval(-1.0f, 1.0f, &times);
      out << "points sampled " << sampled << " times";
      for (const float t : times) {
        out << " " << t;
      }
      out << "\n";
      for (const float t : {0.0f, 0.25f, 0.5f}) {
        const VtValue v = points->GetValue(t);
        out << "points t " << t << " first "
            << (v.IsHolding<VtVec3fArray>() && !v.UncheckedGet<VtVec3fArray>().empty() ?
                    TfStringify(v.UncheckedGet<VtVec3fArray>()[0]) :
                    std::string("-"))
            << "\n";
      }
    }
  }
  else {
    HdSceneIndexPrim prim;
    if (which == 1) {
      const auto inputs = index->GetInputScenes();
      if (!inputs.empty() && inputs.front()) {
        prim = inputs.front()->GetPrim(root);
      }
    }
    else {
      prim = index->GetPrim(root);
    }
    out << prim.primType.GetString() << "\n";
    if (prim.dataSource) {
      HdDebugPrintDataSource(out, prim.dataSource, 0);
    }
  }
  const std::string text = out.str();
  if (buffer && size > 0) {
    const size_t n = std::min(text.size(), size_t(size - 1));
    text.copy(buffer, n);
    buffer[n] = '\0';
  }
  return int(text.size());
}

}  // extern "C"
