# Kendi MayaHydra derlememiz (v0.8.3)

23 Kasım 2026. Moldavite'nın Cycles viewport'u Autodesk'in MayaHydra 0.8.3'ü (MayaUSD 0.38.0 içinde, Maya 2027.3) üzerinde çalışıyor. Kalan sorunların çoğu bu ikilide: ışık ikonu çökmesi, MtoA ile `IsRprimTypeSupported` çökmesi, File > New sonrası kaybolan UV'ler, milimetre kamera birimleri, tipsiz eğriler, 0,1 sn yeniden çizim aralığı, hareket örneği yok. Kullanıcı, Autodesk'in açık kaynak MayaHydra'sını (Apache-2.0) kendimiz derleyip düzeltmeyi seçti. Böylece hdCycles ile son kare aynı kod yolunu paylaşmayı sürdürüyor.

## Aşama 1: değiştirilmemiş v0.8.3

- **Kaynak:** `github.com/Autodesk/maya-hydra`, etiket `v0.8.3` (`422d08a`), alt modül `lib/hydra-viewport-toolbox` (`acd7cde`). `~/silica-build/mayahydra/maya-hydra` altında, yalnız yerelde.
- **Girdiler:**
  - Maya 2027.3 başlıkları;
  - MayaUSD 0.38.0'ın `include/` ve `lib/` klasörleri (`mayaUsdAPI`);
  - USD 25.11: [build-cycles-maya.zsh](../cycles/build-cycles-maya.zsh)'nin MayaUSD'nin kendi USD'sinden kurduğu SDK (`~/silica-build/cycles/maya-usd-sdk`). MayaHydra'nın CMake'i bütün USD kütüphanelerini MayaUSD'nin paketine yönlendiriyor (HYDRA-2506), yani Maya'da tek USD çalışıyor;
  - UFE 7.0.2 başlıkları: Maya 2027.3 Devkit'i (`Autodesk_Maya_2027_3_Update_DEVKIT_Mac.dmg`, 705.379.017 bayt, aps.autodesk.com > Maya > "Maya SDK DevKit downloads"; kullanıcı onayıyla indirildi). DMG salt okunur bağlanıyor ve yalnız `devkit/ufe` dışarı kopyalanıyor.
- **Derleme:** [build-mayahydra.zsh](build-mayahydra.zsh), `~/silica-build/mayahydra/install` altına kuruyor. Ayrıntılar:
  - yalnız arm64 (Autodesk x86_64+arm64 dağıtıyor);
  - `RelWithDebInfo`: çökme yığınlarında satır numarası var;
  - testler kapalı, uyarılar hata sayılmıyor;
  - Hydra Scene Browser yok (Devkit'in Qt'sini ister, Moldavite kullanmıyor).
  - Bu klasördeki `*.patch` dosyaları ad sırasıyla uygulanıyor. Aşama 1'de yama yok.
- **Kullanım (şimdilik yalnız test):** derleme `~/silica-build/mayahydra/modules/mayaHydraSilica.mod` yazıyor.
  - Bu klasör `MAYA_MODULE_PATH`'in başına konunca Maya, aynı adlı (`MAYAHYDRA`) iki modülden ilk bulduğunu tutuyor.
  - O zaman Autodesk'in `lib/maya`'sı eklenti yolunda olmuyor. Bizim `lib/usd`'miz (mayaHydraLib plugInfo) ve MEL betiklerimiz MayaUSD'ninkilerden önce geliyor.
  - Kullanıcıların kurulumunda Autodesk'in kopyasıyla nasıl birlikte duracağı Aşama 2'nin konusu.

  ```bash
  MAYA_MODULE_PATH=$HOME/silica-build/mayahydra/modules /Applications/Autodesk/maya2027/Maya.app/Contents/MacOS/Maya
  ```

### Derlemede bulunan tuzaklar

- MayaUSD'nin `pxrConfig.cmake`'i `garch`'ın bağlantı listesine `OpenGL::GL` yazıyor ama OpenGL'i bulmuyor. [find-opengl.cmake](find-opengl.cmake), `project(maya-hydra)`'dan hemen sonra OpenGL'i buluyor.
- **Arama yolu sırası:**
  - CMake, bağlantı klasörlerini (MayaUSD'nin `lib/`'i dahil) MayaHydra'nın kendi göreli yollarından önce koyuyor.
  - MayaUSD'nin `lib/`'inde Autodesk'in `libmayaHydraLib`, `libflowViewport`, `libhvt` ve `libufeExtensions`'ı aynı `@rpath` adlarıyla duruyor. Düzeltilmezse bizim eklentimiz Autodesk'in kütüphanelerini yüklerdi.
  - Autodesk'in ikililerinde de sıra aynı, ama oradaki klasörler derleme makinesinin yolları; bu makinede yoklar.
  - Derleme kurulumdan sonra yolları yeniden yazıyor: önce kendi klasörümüz, sonra MayaUSD'nin USD'si ve `lib/`'i, sonra Maya. Ardından ikilileri yeniden imzalıyor (ad-hoc).
  - USD SDK'sı (`~/silica-build/cycles`) çalışma zamanında hiç aranmıyor.
- Autodesk'in paketi Flow Viewport API örneklerini (üç Maya eklentisi, bir Hydra procedural'ı ve örneklerin shader keşif eklentisi) dağıtmıyor. Bizim kurulum da onları siliyor.
- `.mod` dosyasında boş bir `icons:` satırı, Maya'nın sonraki satırları yok saymasına yol açtı.
- **Derlemenin kaynağı:**
  - Autodesk'in ikilisi `release/Maya2027.3/v0.8.3` dalında `f7bd8a0` işlemesini bildiriyor. Bu Autodesk'in iç deposu; dışarıdan çekilemiyor. Açık etiket `422d08a`.
  - Dışa açık semboller kütüphane başına 1-5 fark dışında aynı. Farklar derleyicinin ürettiği şablon ve fonksiyon içi statik sembolleri; kaynak farkı değil.

### Doğrulama

- [verify_mayahydra_build.py](verify_mayahydra_build.py) (mayapy) aynı alt süreci iki kez çalıştırıyor: bizim modülle ve modülsüz (Autodesk).
  - **Bizim:** süreçteki bütün MayaHydra ikilileri ve mayaHydraLib USD eklentisi bizim kurulumdan geliyor. `mayaHydraBuildInfo` "v0.8.3-silica" diyor, MEL betikleri bizim.
  - **Autodesk:** hepsi MayaUSD'den geliyor.
  - **İkisi:** aynı delegeler (`HdCyclesPlugin` dahil) ve MayaHydra'yı anan aynı günlük satırları. İkinci mayaHydraLib plugInfo'su yeni bir mesaj eklemiyor. **Geçti.**
- [verify_cycles_viewport_registration.py](../../tests/verify_cycles_viewport_registration.py), bizim MayaHydra ile: **geçti.**
- [run-cycles-viewport-gui.zsh](../../tests/run-cycles-viewport-gui.zsh), bizim MayaHydra ile: sonuçlar project notes'da.

### Lisans

MayaHydra ve hydra-viewport-toolbox Apache-2.0. Derleme iki lisansı `install/licenses/` altına kopyalıyor. Değişikliklerimiz bu klasördeki yamalar. Yamalanan her dosyaya değiştirildiğini söyleyen bir not eklenecek (Aşama 3). Bu derleme şimdilik dağıtılmıyor; dağıtılırsa [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)'ye eklenecek.

## Aşama 2: Autodesk'in MayaHydra'sıyla birlikte durmak

23 Kasım 2026. Araştırma; hangi yolun seçileceğine kullanıcı karar verecek. Deneyler başsız Maya'da [verify_coexistence.py](verify_coexistence.py) ile (yaklaşık 30 sn), diğer delegeler ayrı bir arayüzlü Maya'da [gui_other_delegates.py](gui_other_delegates.py) ile.

### Ölçülenler

1. **Modül önceliği:** `Moldavite.mod`'daki bir `+ MAYAHYDRA` bölümü MayaUSD'ninkini her sürüm numarasında yeniyor (0.8.2, 0.8.3, 9.9.9 denendi): Maya aynı adlı modüllerden ilk bulduğunu tutuyor. `Moldavite.mod` kullanıcının tercih klasöründe (geliştirme kurucusu da `.pkg` de oraya yazıyor) ve orası `/Users/Shared`'den önce aranıyor.
2. **Aynı adlarla iki kopya bir süreçte:** Autodesk'in MayaHydra'sı yüklüyken bizim derlemenin bir kopyası başka bir eklenti adıyla yüklenince macOS ikinci bir `libmayaHydraLib` yüklüyor. USD süreci durduruyor: `FATAL ERROR: multiple debug symbol definitions for 'MAYAHYDRALIB_RENDEROVERRIDE_DEFAULT_LIGHTING'`. Yani iki kopya ancak her küresel ad değişirse yan yana durabilir.
3. **MayaUSD güncellemesi:** MayaUSD 0.37.0 hâlâ kurulu; onu etkin yapıp 0.38.0 için derlenmiş bizimkini önce koyduk.
   - Bizimki yükleniyor ve delegeleri listeliyor. macOS, MayaUSD'nin zaten yüklediği USD kütüphanelerini adlarından yeniden kullanıyor (süreçte tek USD).
   - MayaUSD'nin yüklemediği tek kütüphane, `libusd_hdGp`, eski klasörden geliyor: iki yapının karışımı. Bu karışımın çizimi doğrulanmadı.
   - Eski klasör silinmişse bizimki yüklenemiyor (`Library not loaded: @rpath/libusd_hdGp.dylib`; MayaUSD yolu olmayan bir kopyayla denendi). USD sürümü değişirse semboller tutmayacağı için de yüklenemez (çıkarım).
4. **plugInfo sırası:** modüllerle bizim `mayaHydraLib` plugInfo'muz önce kaydoluyor ve sorun yok.
   - Bir stüdyo ortamı `PXR_PLUGINPATH_NAME`'e MayaUSD'nin `lib/usd`'sini önceden koyarsa kayıt Autodesk'in kütüphanesini gösteriyor.
   - USD o eklentiyi yüklediği an ikinci kopya açılıyor ve süreç duruyor (aynı FATAL).
5. **Diğer delegeler bizim derlemede:** Storm ve Arnold, Autodesk'inkiyle piksel piksel aynı (ortalama fark 0,0000). V-Ray iki derlemede de aynı (12 sn'de neredeyse siyah; V-Ray'in kendi durumu). Viewport 2.0'a dönüş sorunsuz, çökme yok.
6. **Başka kullanan yok:** bu makinedeki 2142 ikiliden MayaUSD'nin kendi kopyaları dışında hiçbiri MayaHydra'nın kütüphanelerine bağlanmıyor (Bifrost, LookdevX, MtoA, V-Ray). Arnold ve V-Ray yalnız Hydra delegesi olarak geliyor.
7. **Ad yüzeyi:**
   - Maya'da: 8 komut; her delege için bir viewport geçersiz kılması ve bir üretim render'ı (`renderer HdCyclesPlugin` ...); 26 MEL global proc'u; `mayaHydra` Python paketi; bir optionVar.
   - USD'de: 6 `TF_DEBUG_CODES` grubu (çift tanım FATAL), 5 ortam ayarı, plugInfo'da adı geçen 18 TfType sınıfı, 4 kütüphane adı.
   - Kaynakta bu adlar binlerce kez geçiyor (`MayaHydra` 1929, `mayaHydra` 986, `FVP_` 939, `hvt`/`HVT_` 2972), yaklaşık 500 dosyada.

### Seçenekler

**A. Aynı adlar, `Moldavite.mod` ile öncelik (devralma).** `Moldavite.mod`'a bir `MAYAHYDRA` bölümü; Maya'da tek MayaHydra bizimki olur.
- **Moldavite kullanıcısı:** düzeltmeler bütün Hydra viewport'larına gelir (Storm, Arnold, V-Ray, Cycles; ışık ikonu çökmesi Storm'da da var). Moldavite'nın kodu değişmez (`mayaHydraRenderOverride_HdCyclesPlugin`).
- **Autodesk'inki:** hiç yüklenmez. Storm, Arnold ve V-Ray bizim derlemeyle çalışır (bugün aynı piksel). Bu delegelerdeki hatalar artık bizim sorumluluğumuz. Hydra Scene Browser yok (Devkit'in Qt'siyle derlenebilir).
- **MayaUSD güncellenince:** Moldavite yeniden derlenmedikçe bizimki devralmayı sürdürür.
  - Aynı USD ve eski klasör duruyorsa karışık kütüphanelerle çalışır (deney 3).
  - Eski klasör silinmiş ya da USD değişmişse MayaHydra yüklenmez. O kullanıcıda hiçbir Hydra viewport'u açılmaz; Moldavite güncellenene ya da bölüm kaldırılana kadar.
  - Her MayaUSD sürümü için yeniden derleme gerekir (betik, yaklaşık 10 dk, sonra kontroller).
- **Risk:** `PXR_PLUGINPATH_NAME`'i elle ayarlayan bir ortamda çökme (deney 4).
- **Paket ve kaldırma:** yaklaşık 11 MB kurulum Moldavite'nın içinde. `install-maya-module.zsh` ve `.pkg` postinstall'ı `Moldavite.mod`'a bölümü yazar. Kaldırınca (`Moldavite.mod` silinince) sonraki açılışta Autodesk'inki geri gelir; sahneler ve geçersiz kılma adları aynı kalır.
- **İş:** modül ve paket yaklaşık yarım gün. Aşama 3 yamaları doğrudan uygulanır.

**A+. Korumalı devralma: A ve üç koruma.**
1. Derleme hangi MayaUSD için yapıldığını (sürüm ve klasör adı) bir bildirim dosyasına yazar.
   - Kurucu bölümü yalnız etkin MayaUSD uyuyorsa yazar.
   - Moldavite'nın açılış kodu her açılışta karşılaştırır. Uymuyorsa bölümü `Moldavite.mod`'dan çıkarır ve "Maya'yı yeniden başlatın" der; sonraki açılışta Autodesk'inki gelir.
   - O tek oturumda Hydra viewport'u açılmaz. Bizimki yanlış MayaUSD'ye karşı, Autodesk'inki eklenti yolunda değil; aynı oturumda geri dönülemez (deney 4'teki çökme).
2. Bir yama: eklenti yüklenirken `mayaHydraLib` kaydı kendi kütüphanesini göstermiyorsa ya da MayaUSD/USD sürümü derlendiğinden farklıysa yüklemeyi açık bir hata mesajıyla reddeder. Çökme yerine hata mesajı.
3. İsteğe bağlı: Moldavite ayarlarında devralmayı kapatan bir anahtar (sonraki açılışta geçerli).
- **İş:** yaklaşık 1 gün. Her MayaUSD sürümünde yeniden derleme.

**B. Yeniden adlandırılmış `silicaHydra` (yan yana).** Moldavite'nın Cycles viewport'u kendi kopyasında, diğer delegeler Autodesk'in kopyasında.
- **Moldavite kullanıcısı:** düzeltmeler yalnız Moldavite'nın viewport'una gelir. Storm ve Arnold viewport'larındaki Autodesk hataları kalır.
- **Autodesk'inki:** değişmeden yüklü. O da `HdCyclesPlugin`'i listeler (bugünkü yol, yedek olarak kalır).
- **MayaUSD güncellenince:** yalnız `silicaHydra` kırılır (aynı yükleme sorunları). Moldavite bunu görüp aynı oturumda Autodesk'in Cycles geçersiz kılmasına bugünkü geçici çözümleriyle dönebilir; diğer viewport'lar etkilenmez.
- **İş: büyük.**
  - Deney 2, her küresel adın değişmesi gerektiğini gösteriyor: kütüphaneler, debug kodları, ortam ayarları, TfType sınıfları ve plugInfo, Maya komutları, geçersiz kılma ve `renderer` adları, MEL ve Python adları.
  - macOS, dışa açık zayıf sembolleri (şablonlar, fonksiyon içi statikler) aynı adlı kütüphaneler arasında birleştiriyor. Bu yüzden ya C++ adları da değişmeli ya da her şey statik bağlanıp gizli görünürlükle tek bir `silicaHydra.bundle` olmalı.
  - Kaynak üzerinde betikli bir ad değiştirme gerekiyor (yaklaşık 500 dosya); her MayaHydra sürümünde yeniden çalıştırılıp denetlenmesi gerek.
  - Moldavite'da geçersiz kılma adı ve sahne dizininin prim yolları (`/MayaHydraViewportRenderer/...`) değişir.
  - Tahmin: 3-5 gün, sonra her sürümde birkaç saat ile bir gün arası.
  - Doğrulama: deney 2'nin tersi, iki MayaHydra birlikte yüklü ve iki panelde çalışıyor.
- **Paket ve kaldırma:** `silicaHydra` Moldavite'nın eklenti klasöründe, başka modüle dokunulmaz. Kaldırma Moldavite'yı silmek.

**C. Düzeltmeleri Autodesk'e göndermek** (Apache-2.0; katkı için Autodesk'in CLA'sı gerekir). Kabul edilenler gelecekteki bir MayaUSD'yle herkese gelir ve çatal küçülür. Zamanlama bizde değil; A ya da B'nin yanında yürür, tek başına değil.

**Reddedilen: Autodesk'in kurulumundaki dosyaları değiştirmek.** Yönetici yetkisi ister, her MayaUSD güncellemesi ya da onarımı siler, makinedeki her kullanıcıyı etkiler.

### Öneri

**A+ şimdi, C yanında.**
- Süreçte tek MayaHydra kalıyor. Deney 2'deki FATAL türünden bir çakışma yapısal olarak olamıyor; deney 4'teki risk yamayla hata mesajına dönüyor.
- Aşama 3 yamaları küçük ve Autodesk'e gönderilebilir kalıyor. Moldavite'nın kodu değişmiyor.
- Storm ve Arnold bugün bizim derlemede piksel piksel aynı, ışık ikonu çökmesi düzeltilince onlar da kazanıyor.
- Bedeli, her MayaUSD sürümünde yeniden derleme ve uyumsuz MayaUSD'yle açılan tek oturumda Hydra viewport'unun olmaması.
- Moldavite geniş dağıtılır ve kullanıcıların Storm/Arnold viewport'una dokunmak kabul edilemez olursa B'ye geçilir. Aşama 3 yamaları iki yolda da aynı (B = A + ad değiştirme katmanı), boşa iş olmaz.

## Aşama 3: A+ (korumalı devralma)

Kullanıcı A+'yı seçti (23 Kasım 2026). C (düzeltmeleri Autodesk'e göndermek) yok: GitHub kuralı gereği kod hiçbir yere açık gitmiyor; yamalar yalnız küçük ve temiz tutuluyor.

### Korumalar

1. **Bildirim:** [build-mayahydra.zsh](build-mayahydra.zsh), kuruluma `silica-mayahydra.json` yazıyor. İçinde derlemenin hangi MayaUSD için yapıldığı var (sürüm, `lib/` klasörünün gerçek yolu, USD sürümü ve klasörü), ayrıca Maya sürümü ve yamaların sha256'sı.
2. **Kurucu:** [install-maya-module.zsh](../../install-maya-module.zsh), Maya'ya hangi MayaUSD'yi çalıştırdığını soruyor (aynı tercihlerle mayapy, `userSetup.py`'siz). `Moldavite.mod`'a `+ MAYAHYDRA` bölümünü yalnız bildirimdeki MayaUSD ise yazıyor.
   - **Şimdilik isteğe bağlı:** bölüm yalnız `SILICA_MAYAHYDRA=1` ile yazılıyor; verilmezse Autodesk'in MayaHydra'sı kalıyor. Kullanıcının kendi Maya'sı ancak o karar verince geçiyor; ana oturumun kurucuyu yeniden çalıştırması onu geçirmiyor. Geçişten sonra varsayılan açılabilir.
   - `SILICA_MAYAHYDRA_DIR` derlemeyi seçiyor (varsayılan `~/silica-build/mayahydra/install`).
   - Kod: [silica_mayahydra.py](../../maya_scripts/silica_mayahydra.py) (`section_for`).
3. **Açılış denetimi:** [userSetup.py](../../maya_scripts/userSetup.py) her açılışta, MayaHydra yüklenmeden önce `silica_mayahydra.startup_check()`'i çağırıyor.
   - `MAYAHYDRA` modülü bizim derlemeyse ve Maya başka bir MayaUSD çalıştırıyorsa bölüm, onu tanımlayan `.mod` dosyasından çıkıyor (başka bir `MAYAHYDRA` bölümüne dokunulmuyor).
   - Kullanıcıya "Maya'yı yeniden başlatın" deniyor (arayüzde bir pencere, toplu işte uyarı satırı).
   - Sonraki açılışta Autodesk'in MayaHydra'sı geliyor. Denetim hiçbir zaman hata fırlatmıyor.
4. **Eklentinin kendisi:** [mayahydra-silica.patch](mayahydra-silica.patch), `plugin.cpp`'deki `silicaRuntimeProblem`, `initializePlugin`'in en başında iki durumda yüklemeyi gerekçesiyle reddediyor:
   - süreçteki MayaUSD (`libmayaUsdAPI`) ya da USD (`libusd_plug`), derlemenin bağlandıklarından başkaysa (`SILICA_MAYAUSD_LIB_DIR`, `SILICA_USD_LIB_DIR`, CMake'ten);
   - USD'nin `mayaHydraLib` plugInfo kaydı bizim kütüphanemizi göstermiyorsa.
   - Maya devam ediyor; çökme yerine hata satırı.

### Doğrulama

- [test_silica_mayahydra.py](../../tests/test_silica_mayahydra.py), Maya'sız: bölüm yalnız doğru MayaUSD için (sembolik bağla da), başka bir `MAYAHYDRA` bölümü korunuyor, açılış denetiminin dört durumu. 6 test geçti.
- [verify_silica_mayahydra.py](../../tests/verify_silica_mayahydra.py), mayapy, geçici `MAYA_APP_DIR` (kullanıcının `Moldavite.mod`'una dokunmuyor). [run-all-tests.zsh](../../run-all-tests.zsh)'de. **Geçti:**
  - **Kurucu:** bölüm yazıldı, Maya bizim MayaHydra'yı yükledi.
  - **Güncelleme benzetimi:** MayaUSD 0.37.0'ın modülleri, yeni kurulmuş bir MayaUSD gibi `Moldavite.mod`'dan sonra okunuyor.
    - Açılış denetimi bölümü çıkardı ve yeniden başlatma istedi.
    - Aynı oturumda eklenti reddetti ("built for the MayaUSD in …0.38.0…/lib … runs …0.37.0…/lib"); Maya devam etti.
    - Yeniden açılışta 0.37.0'ın kendi MayaHydra'sı yüklendi.
  - **Kurucu, 0.37.0 etkinken:** bölüm yazmadı; `SILICA_MAYAHYDRA=1` verilmeyince de yazmadı.
  - **Stüdyo `PXR_PLUGINPATH_NAME`'i:** eklenti reddetti ("USD's "mayaHydraLib" plug-in is …"); USD artık Maya'yı durdurmuyor.
- [verify_coexistence.py](verify_coexistence.py), korumalı derlemeyle: deney 3 ve 4 artık ret (korumasızken karışık kütüphane ve FATAL'dı). Deney 2 değişmedi: aynı adlı iki kopya yine yüklenirken çöküyor, koruma o noktadan önce çalışamaz.
- **Arayüzlü Maya** ([run-gui.zsh](run-gui.zsh) + [gui_other_delegates.py](gui_other_delegates.py)): korumalı derlemede Storm, Arnold ve V-Ray, Autodesk'inkiyle piksel piksel aynı; Viewport 2.0'a dönüş sorunsuz.
- **Yeniden üretilebilirlik:** yama temiz bir v0.8.3'e uygulanınca kaynak ağacıyla birebir aynı. Derleme betiği ağaçta yama dışı bir değişiklik görürse duruyor.

### Açık

- `.pkg` (`build-macos-pkg.zsh`) bizim MayaHydra'yı henüz taşımıyor ve bölümü yazmıyor; kullanıcının kendi Maya'sı da henüz geçmedi (karar ana oturumun ve kullanıcının).
- **Not:** açılış denetimi, kullanıcının gerçek `Moldavite.mod`'uyla açılan her Maya'da çalışıyor. `MAYAHYDRA` Autodesk'inkiyse hiçbir şey yapmıyor; kendi geliştirme modül dosyamızı (`~/silica-build/mayahydra/modules`) da başka bir MayaUSD'de boşaltıyor, ki tasarımı bu. Yalnız MayaHydra'yı sınayan deneyler bu yüzden `MAYA_SKIP_USERSETUP_PY=1` ile çalışıyor.

## Aşama 3b: çökmeler

GUI denemeleri [run-gui.zsh](run-gui.zsh) ile ayrı bir Maya'da çalışıyor; ortak parçalar [gui_common.py](gui_common.py)'de:
- **App Nap kapalı.** Arkadaki ya da kilitli ekrandaki bir Maya'da Qt zamanlayıcıları birkaç saniye sonra hiç tetiklenmiyordu, adımlar duruyordu.
- **Adımlar.** Maya'nın olay döngüsü adımlar arasında dönüyor.
- **Kayıt.** Her adım hemen `result.json`'a yazılıyor; çökme yığını ve takılma örneği alınıyor.
- **Sıra.** Başka bir oturumun Maya'sı açıkken beklenip boş bir anda başlanıyor.

### `IsRprimTypeSupported` çökmesi (MtoA): düzeltildi

- **Yeniden üretme:** [gui_viewport_cycle.py](gui_viewport_cycle.py). MtoA yüklü; Viewport 2.0'da yaratılmış bir ışık; panel Storm → VP2 → Storm; sonra ışığın `aiExposure`'ı değişiyor.
  - Autodesk'in 0.8.3'ü ilk değişiklikte çöküyor (`HdRenderIndex::IsRprimTypeSupported`'ta segfault).
  - Bizim yamasız derleme de aynı yerde: `lightAdapter.cpp:198` → `adapter.cpp:299` → `adapter.cpp:133` → `mayaHydraSceneIndex.cpp:1275`.
- **Kök neden:** viewport Hydra'dan çıkınca `MtohRenderOverride::ClearHydraResources` çerçeve geçişinin render index'ini siliyor. Maya sahne dizini (`MayaHydraSceneIndex`) için ise yalnız kendi referansını bırakıyor (`_ClearMayaHydraSceneIndex`).
  - Adaptörlerin Maya geri çağrılarını kaldıran `_Destroy()` yalnız sahne dizininin yıkıcısında çalışıyor.
  - Başka bir yer referans tuttuğu için eski sahne dizini yaşamaya devam ediyor; ışık adaptörünün öznitelik geri çağrısı silinmiş render index'e gidiyor.
  - `HasRenderDelegate()`'in `_isTearingDown` koruması zaten var, ama `_Destroy()` hiç çalışmadığı için devreye girmiyordu.
- **Düzeltme** ([mayahydra-silica.patch](mayahydra-silica.patch)):
  - `_ClearMayaHydraSceneIndex`, render index giderken sahne dizinini hemen yıkıyor (yeni, herkese açık `MayaHydraSceneIndex::Teardown()`).
  - `_Destroy()` bir kez çalışıyor, ve yedek yol eşleyicisini yalnız hâlâ kendisininkiyse siliyor. Geç çalışan bir yıkıcı yeni sahne dizininin eşleyicisini silmesin diye.
  - Değişen dosyalarda "Modified by Moldavite" notu var.
- **Doğrulama:**
  - Bizim derlemede aynı betik 17 adımın hepsini çökmeden bitiriyor: üç `aiExposure` değişikliği, `addAttr`/`setAttr`, File > New çeşidi.
  - [check-fixes-gui.zsh](check-fixes-gui.zsh) bunu tekrarlanabilir yapıyor.
  - Moldavite'nın GUI denetimi bu derlemeyle (MtoA: wiring, look, lights) geçti: wiring 10/10, altın sahneler 1,000, ışıklar 1,000.
  - Başsız denetimler (`verify_mayahydra_build`, `verify_silica_mayahydra`, `verify_coexistence`) geçti. Yama temiz v0.8.3'ü birebir üretiyor.
- **Kanıtlanmayan çeşit:** proje notlarındaki "File > New'den hemen sonra yaratılan nesnede `addAttr`" çeşidi bu betikle Autodesk'in derlemesinde de çökmedi (3 deneme; MtoA paneli her seferinde VP2'ye çevirdi).
  - Yığını aynı olduğu için büyük olasılıkla aynı kök neden, ama ayrıca kanıtlanmadı.
  - Moldavite'nın GUI denetimindeki 2,5 sn'lik bekleme bu yüzden şimdilik kalıyor; o dosya da ana oturumun.

### Işık ikonu çökmesi (`UpdateFromDelta`): bugün yeniden üretilemiyor

21 Kasım'da bulunan deneme (scene_probe.py) ana oturumun kaydından geri getirildi: [gui_light_icon_probe.py](gui_light_icon_probe.py).
- **O günkü sıra:** önce mayaUsdPlugin ve mayaHydra, sonra File > New, küp ve ışık; Single Perspective View; panelin Viewport 2.0'dan Storm'a ilk geçişi.
- **O günkü sonuç:** directional ve area ışıkta 2/2 çöküş, boş tercihlerde de; ışıksız ya da ikonlar gizliyken hiç.
- **Bugün, Autodesk'in aynı 0.8.3 ikilisiyle aynı betik: 0/5 çöküş.**
  - directional (kullanıcı tercihleri, boş tercihler; App Nap'li ve App Nap'siz);
  - area;
  - directional, bir kez daha.
- [gui_light_icons.py](gui_light_icons.py)'de de 0 çöküş: 6 ışık türü, ikon açık, seçili ve seçisiz, VP2 ↔ Storm.

Moldavite'nın geçici çözümü (Moldavite viewport'unda ışık ikonlarını kapatmak) zararsız bir önlem olarak kalıyor.

Kodda şüpheli bir yer var ama yamalanmadı, çünkü kanıtlanamıyor: `UpdateFromDelta` dizin tamponunu (`MIndexBuffer::map()`) boş işaretçi denetimi olmadan ve 32 bit sayarak okuyor. 16 bitlik ya da eşlenemeyen bir tampon çöktürebilirdi. Çökme yeniden görülürse, yığın ve satır numarası bu derlemeyle alınıp ilk bakılacak yer burası.

**24 Kasım, bizim derlemeyle:**
- Çökme 7/7 görüldü (MtoA'sız File > New sonrası ikonlar açık). Yığın: `UpdateFromDelta + 2288` (`renderItemAdapter.cpp:524`).
- lldb'ye göre bu adres `bl MIndexBuffer::map()`'in dönüş adresi. Maya'nın `map()`'i `OGSMayaIndexBuffer::acquireCPU`'ya kuyruk çağrısıyla gidiyor, yani çökme Maya'nın kendi okumasının içinde. Null denetimi işe yaramazdı; önlem ışık ikonu öğelerini hiç okumamak olurdu (brif: `/tmp/silica-s3/briefs/mayahydra-light-icons.md`).
- Aynı gün sonra 39 elle ikon açma durumunda ve 32c4a64 öncesi davranışın taklidinde çökme yeniden üretilemedi; yama yapılmadı. Ayrıntılar: project notes, GUI adımı `icons` ([gui_cycles_viewport.py](../../tests/gui_cycles_viewport.py)).

### File > New / Open'da kaybolan UV'ler: kök neden bulundu, MayaHydra içinde düzeltilemedi

[gui_uvs.py](gui_uvs.py) bunu ölçüyor: dokulu bir düzlemin `st`'si, MayaHydra'nın verdiği hâliyle (Moldavite'nın `describe` aracıyla, Cycles delegesinde; Moldavite'nın koduna salt okuma).
- **Sonuçlar, Autodesk'in ve bizim derlemede aynı:**
  - Viewport 2.0'da kurulup sonra geçilen sahne: 4 UV.
  - Oturumun ortasında yapılan yeni dokulu materyal: 121 UV, sorun yok.
  - Delege açıkken File > New ve File > Open: 0 UV.
- **Kök neden** (hata ayıklama derlemesinde `MShaderInstance::requiredVertexBuffers` yazdırıldı): Hydra geçersiz kılması açıkken File > New / Open'dan sonra Viewport 2.0, yeni sahnenin materyallerine dokusuz shader veriyor. Bu shader yalnız konum ve normal istiyor; Maya da UV akışı hiç üretmiyor.
  - MayaHydra'nın geç gelen UV'yi okuması bu yüzden işe yaramıyor, çünkü UV hiç gelmiyor.
  - `MayaHydraPreRender`'ın görüntü kipini dokulu yapmak ve onun gölgeli öğeleri çizmesi de denendi; etkisiz.
- **İşe yarayan:** panelin Textured'ı Python'dan bir kez kapatılıp açılınca (sahne kurulduktan hemen sonra, 1 sn ya da 3 sn sonra) Maya yeni, görünen, UV'li bir öğe yapıyor; eskisini gizliyor.
- **MayaHydra'nın içinden aynısı işe yaramadı.** Dört yol denendi:
  - kAfterNew/Open'dan sonra boşta;
  - ilk kareden sonra boşta;
  - tek seferlik `MTimerMessage` ile;
  - zamanlayıcıdan boşa.
  - Komut her seferinde çalıştı, ama dokulu öğe gelmedi. Kaynak ve kurulum işlenmiş yamaya döndü; yamaya UV için bir şey girmedi.
- **Sonuç:**
  - Moldavite'nın geçici çözümü (sahne değişirken Viewport 2.0'a gidip dönmek) kalıyor.
  - Daha hafif bir Moldavite çözümü mümkün görünüyor: sahne değişiminden sonra paneldeki Textured'ı Python'dan bir kez kapatıp açmak. Bu `silica_viewport.py`'de, yani ana oturumun dosyasında; karar onun.

## Aşama 3c: çizim zamanlayıcısı

MayaHydra'nın `MtohRenderOverride::_TimerCallback`'i delege yakınsayana kadar saniyede 10 kez `refresh -f` çalıştırıyor. Moldavite'nın sahne dizini (`1a90f1f`) de yamalı hdCycles'ın her yeni görüntüsünde bir çizim istiyor. İkisi birlikte Maya'yı gereksiz yere çiziyordu.

- **Ölçüm:** [gui_redraw.py](gui_redraw.py), ağır sahne (400 küre, 3 alan ışığı, 256 örnek, viewport 3630×1398); kamera kaydırmayla üç render.

  | Durum | çizim/sn | yeni Cycles görüntüsü/sn | ana iş parçacığı CPU | süreç CPU | yakınsama |
  |---|---|---|---|---|---|
  | Önce (bizim derleme, Moldavite kancası açık) | 11,6–12,0 | 1,9–2,3 | %17,5–19 | %50–58 | 6,2–6,8 sn |
  | Sonra (yamalı) | 2,2–2,4 | 2,1–2,2 | %3,9–4,2 | %27–29 | 5,6–5,8 sn |
  | Sonra, Moldavite kancası kapalı (`SILICA_VIEWPORT_EVENT_REDRAW=0`) | 9,9–10,0 | 2,0–2,2 | %16–18 | %49–58 | 6,0–6,4 sn |
  | Yakınsamış (hepsi) | 0–0,25 | 0 | <%1 | ~%1 | |

  Yani render sürerken çizimlerin ~%80'i zamanlayıcıdandı ve yeni görüntü göstermiyordu.
- **Düzeltme** ([mayahydra-silica.patch](mayahydra-silica.patch), `renderOverride.cpp`):
  - Renderer `HdCyclesPlugin`, Moldavite'nın görüntü kancası kurulu ve açıksa (Moldavite'nın dışa açık `silica_hd_redraw_stats`'ı çalışma zamanında aranıyor) zamanlayıcı yalnız son çizimden 1 sn geçmişse çizdiriyor. Görüntüler bir gün gelmezse yedek olarak.
  - Storm, Arnold, V-Ray, Autodesk'in derlemesi ve kancası kapalı Moldavite eskisi gibi.
  - Moldavite dosyası değişmedi.
- **Doğrulama:**
  - Moldavite'nın GUI denetimi (MtoA: wiring, look, latency) bu derlemeyle geçti; altın sahneler 1,000.
  - **Ağır sahne düzenlemeleri** ekranda 0,09–0,256 sn'de, ölçüt (0,3 sn) içinde. Ana oturumun aynı düzenekle Autodesk'in MayaHydra'sı ve Moldavite kancasıyla koşusu (`rd4-e1`): 0,126–0,256 sn. Düzenleme başına Maya CPU'su 0,77–0,90 sn'den 0,53–0,70 sn'ye indi.

## Kapsam dışı bırakılanlar (kullanıcının kararıyla)

- **Kamera birimleri (mm) ve tipsiz eğriler:**
  - Moldavite'nın sahne dizini bunlar için zaten son karenin değerlerini veriyor: kamera lens değerleri (cm), Moldavite'nın kendi `BasisCurves` prim'leri.
  - Bu katmanlar son kareyle eşlik için kalmak zorunda; MayaHydra'da düzeltmek bir şey kazandırmaz.
- **Hareket örnekleri** (viewport'ta hareket bulanıklığı): kullanıcı viewport'ta hareket bulanıklığı istemiyor. Ana oturumun bulgularına göre MayaHydra 0.8.3'ün örnekleri:
  - yalnız açılış ve kapanış;
  - ancak yeniden değerlendirmeden sonra geliyor;
  - deforme olan mesh'ler için yok;
  - render'ı döngüde yeniden başlatıyor.
- **UV geçici çözümü:** daha hafif Moldavite çözümü (sahne değişiminden sonra Textured aç-kapa) ana oturumun "kalan boşluklar" işine gidiyor; girdi [gui_uvs.py](gui_uvs.py) ve yukarıdaki bulgular.

## Son durum

### Yamanın içeriği

[mayahydra-silica.patch](mayahydra-silica.patch), v0.8.3'e karşı. Değişen her dosyada "Modified by Moldavite" notu var.

1. **Yükleme koruması** (`plugin.cpp`, `mayaPlugin/CMakeLists.txt`): başka bir MayaUSD/USD'de ya da başka bir `mayaHydraLib` plugInfo kaydında eklenti, gerekçesini yazıp yüklemeyi reddediyor.
2. **Sahne dizini render index'iyle birlikte yıkılıyor** (`mayaHydraSceneIndex.h/.cpp`, `renderOverride.cpp`: `Teardown()`, `_ClearMayaHydraSceneIndex`): MtoA'lı `IsRprimTypeSupported` çökmesi.
3. **Çizim zamanlayıcısı** (`renderOverride.cpp`, `_TimerCallback`): Moldavite her Cycles görüntüsünde çizdirirken zamanlayıcı geri çekiliyor.
4. **Maya to Hydra Settings penceresi** (`renderGlobals.cpp`, 5 Aralık 2026): etiketler ayarın anahtarı (`cycles:integrator:max_bounce`) yerine okunur adı ("Max Bounce"). Addaki parantezli not ve anahtar ipucuna gidiyor. Etiket sütunu 220 piksel, map (dama) düğmeleri yok. Eskiden 38 etiket soldan kesiliyordu. `attrControlGrp` ipucunu kaçışsız bir MEL komutuna yazıyor: ipucunda satır sonu ya da çift tırnak olursa denetim hiç oluşmuyor, bu yüzden ikisi de temizleniyor. GUI kapısının `rslayout` adımı pencereyi denetliyor.

### Moldavite'nın geçici çözümleri

| Geçici çözüm | Durum |
|---|---|
| Moldavite viewport'unda ışık ikonları kapalı (ışık ikonu çökmesi) | Kalıyor, zararsız önlem: çökme bugün Autodesk'in derlemesinde de yeniden üretilemiyor (0/5) |
| File > New / Open'da paneller Viewport 2.0'a gidip dönüyor (UV'ler) | Kalıyor; daha hafif seçenek (Textured aç-kapa) ana oturumda |
| GUI denetiminde File > New'den sonra 2,5 sn bekleme (MtoA + `addAttr` çökmesi) | Kalıyor: düzeltme büyük olasılıkla bunu da kapsıyor ama bu çeşit ayrıca kanıtlanmadı |
| Kamera ve eğri katmanları (sahne dizini) | Kalıyor: son kareyle eşlik |
| Her yeni Cycles görüntüsünde çizim (`1a90f1f`) | Kalıyor; bizim derlemede zamanlayıcı artık onu tekrarlamıyor |

### Kullanıcının kendi Maya'sını bizim derlemeye geçirmek (kullanıcı karar verince)

1. Derleme `~/silica-build/mayahydra/install`'da, MayaUSD 0.38.0 için. Yeniden kurmak için: `zsh spike/mayahydra/build-mayahydra.zsh`.
2. Maya'yı kapatın, sonra: `SILICA_MAYAHYDRA=1 zsh install-maya-module.zsh`.
   - Bu, `~/Library/Preferences/Autodesk/maya/2027/modules/Moldavite.mod`'u yeniden yazar ve sonuna `+ MAYAHYDRA` bölümünü ekler, ama yalnız etkin MayaUSD derlemeninkiyse.
   - Kurucu sonucu "MayaHydra: …" satırında söyler.
3. Maya'yı açın, Script Editor'da `mayaHydraBuildInfo -gitBranch` yazın. Bizim derlemede `v0.8.3-silica` döner, Autodesk'inkinde `release/Maya2027.3/v0.8.3`.
4. **Geri dönmek için:** kurucuyu `SILICA_MAYAHYDRA=1` olmadan yeniden çalıştırın; bölüm gider, sonraki açılışta Autodesk'inki gelir.
5. **MayaUSD güncellenince:** Moldavite'nın açılış denetimi bölümü kendisi çıkarır ve yeniden başlatma ister. Yeni MayaUSD için `build-mayahydra.zsh`'deki `mayausd` yolu güncellenip yeniden derlenir, sonra 2. adım.
6. `.pkg` bizim MayaHydra'yı henüz taşımıyor; bu yol geliştirme makinesi içindir.
