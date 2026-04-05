# Turkish AI Spell Corrector

Seq2Seq + Bahdanau Attention mimarisi ile Türkçe yazım düzeltme uygulaması.

**C++ Win32 GUI** — ONNX Runtime inference, DirectML GPU desteği (AMD/NVIDIA/Intel).

## Özellikler

- Hashtag ile ayrılmış etiketleri (#tag1#tag2) otomatik düzeltir
- Karakter seviyesinde Seq2Seq + Attention AI modeli
- DirectML ile GPU hızlandırma (AMD Radeon, NVIDIA, Intel destekli)
- GPU bulunamazsa otomatik CPU fallback
- Multi-thread dosya işleme
- İlerleme barı ve log paneli
- Win32 native GUI (ek framework gerektirmez)

## Kullanım

1. `spell_corrector.exe`'yi ONNX dosyaları ile aynı klasöre koyun
2. Uygulamayı çalıştırın
3. "Seç..." ile `.txt` dosyanızı seçin
4. "AI ile Düzelt" butonuna basın
5. Dosyadaki etiketler otomatik düzeltilir

## Gerekli Dosyalar

| Dosya | Açıklama |
|-------|----------|
| `spell_corrector.exe` | Ana uygulama |
| `encoder.onnx` | Encoder ONNX modeli |
| `decoder.onnx` | Decoder ONNX modeli |
| `vocab.json` | Karakter sözlüğü |
| `model_info.json` | Model parametreleri |
| `onnxruntime.dll` | ONNX Runtime kütüphanesi |
| `onnxruntime_providers_shared.dll` | ONNX paylaşımlı kütüphane |

## Model

- **Mimari**: Seq2Seq + Bahdanau Attention (Encoder-Decoder)
- **Eğitim verisi**: 262K Türkçe cümle (27 kitap)
- **Vocab**: 98 karakter (Türkçe harfler, rakamlar, özel karakterler)
- **Framework**: PyTorch + DirectML (AMD GPU üzerinde eğitildi)
- **Inference**: ONNX Runtime + DirectML

## Derleme

MSVC ile derleme:

```batch
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cl /O2 /EHsc /std:c++17 /utf-8 /I"C:\onnxruntime_dml\build\native\include" ^
   /Fe:spell_corrector.exe spell_corrector_gui.cpp ^
   /link /SUBSYSTEM:WINDOWS /LIBPATH:"C:\onnxruntime_dml\runtimes\win-x64\native" ^
   onnxruntime.lib comdlg32.lib user32.lib gdi32.lib comctl32.lib shell32.lib
```

## Lisans

MIT License
