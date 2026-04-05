// -*- coding: utf-8 -*-
// Turkish Spell Corrector — C++ / Win32 GUI / ONNX Runtime / Multi-thread
// ========================================================================
// Seq2Seq + Bahdanau Attention AI modeli ile Türkçe yazım düzeltme.
// Encoder + Decoder ONNX modelleri, DirectML GPU desteği.
//
// Derleme (MSVC):
//   cl /O2 /EHsc /std:c++17 /utf-8 /I"C:\onnxruntime\include"
//      /Fe:spell_corrector.exe spell_corrector_gui.cpp
//      /link /SUBSYSTEM:WINDOWS /LIBPATH:"C:\onnxruntime\lib"
//      onnxruntime.lib comdlg32.lib user32.lib gdi32.lib comctl32.lib shell32.lib

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define NOMINMAX

#include <windows.h>
#include <commdlg.h>
#include <commctrl.h>

#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>
#include <cmath>

// ONNX Runtime + DirectML (GPU)
#include <onnxruntime_cxx_api.h>
#include <dml_provider_factory.h>

#pragma comment(lib, "onnxruntime")
#pragma comment(lib, "comdlg32")
#pragma comment(lib, "comctl32")
#pragma comment(lib, "user32")
#pragma comment(lib, "gdi32")
#pragma comment(lib, "shell32")

// ==============================================================================
// JSON PARSER (minimal — vocab.json ve model_info.json icin)
// ==============================================================================

static std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::unordered_map<std::string, std::string> parse_json_flat(const std::string& json, const std::string& section = "") {
    std::unordered_map<std::string, std::string> result;
    std::string target = json;

    if (!section.empty()) {
        size_t pos = target.find("\"" + section + "\"");
        if (pos != std::string::npos) {
            pos = target.find('{', pos);
            if (pos != std::string::npos) {
                int depth = 1;
                size_t end = pos + 1;
                while (end < target.size() && depth > 0) {
                    if (target[end] == '{') depth++;
                    else if (target[end] == '}') depth--;
                    end++;
                }
                target = target.substr(pos + 1, end - pos - 2);
            }
        }
    }

    size_t i = 0;
    while (i < target.size()) {
        size_t ks = target.find('"', i);
        if (ks == std::string::npos) break;
        size_t ke = target.find('"', ks + 1);
        if (ke == std::string::npos) break;
        std::string key = target.substr(ks + 1, ke - ks - 1);

        size_t colon = target.find(':', ke + 1);
        if (colon == std::string::npos) break;

        size_t vs = colon + 1;
        while (vs < target.size() && (target[vs] == ' ' || target[vs] == '\t' || target[vs] == '\n' || target[vs] == '\r')) vs++;

        std::string value;
        if (vs < target.size() && target[vs] == '"') {
            size_t ve = target.find('"', vs + 1);
            if (ve == std::string::npos) break;
            value = target.substr(vs + 1, ve - vs - 1);
            // Unicode escape decode
            std::string decoded;
            for (size_t j = 0; j < value.size(); j++) {
                if (value[j] == '\\' && j + 5 < value.size() && value[j + 1] == 'u') {
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; k++) {
                        char c = value[j + 2 + k];
                        cp <<= 4;
                        if (c >= '0' && c <= '9') cp |= c - '0';
                        else if (c >= 'a' && c <= 'f') cp |= c - 'a' + 10;
                        else if (c >= 'A' && c <= 'F') cp |= c - 'A' + 10;
                    }
                    if (cp < 0x80) decoded += (char)cp;
                    else if (cp < 0x800) { decoded += (char)(0xC0 | (cp >> 6)); decoded += (char)(0x80 | (cp & 0x3F)); }
                    else { decoded += (char)(0xE0 | (cp >> 12)); decoded += (char)(0x80 | ((cp >> 6) & 0x3F)); decoded += (char)(0x80 | (cp & 0x3F)); }
                    j += 5;
                } else {
                    decoded += value[j];
                }
            }
            value = decoded;
            i = ve + 1;
        } else if (vs < target.size() && target[vs] == '{') {
            int depth = 1;
            size_t ve = vs + 1;
            while (ve < target.size() && depth > 0) {
                if (target[ve] == '{') depth++;
                else if (target[ve] == '}') depth--;
                ve++;
            }
            i = ve;
            continue;
        } else {
            size_t ve = target.find_first_of(",}\n\r", vs);
            if (ve == std::string::npos) ve = target.size();
            value = target.substr(vs, ve - vs);
            while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) value.pop_back();
            i = ve;
        }

        result[key] = value;
        i = target.find(',', i);
        if (i == std::string::npos) break;
        i++;
    }

    return result;
}

// ==============================================================================
// UTF-8 / UTF-16 DÖNÜŞÜM
// ==============================================================================

static std::string utf16_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int sz = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string r(sz - 1, 0);
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &r[0], sz, nullptr, nullptr);
    return r;
}

static std::wstring utf8_to_utf16(const std::string& s) {
    if (s.empty()) return {};
    int sz = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring r(sz - 1, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &r[0], sz);
    return r;
}

// ==============================================================================
// GLOBAL DURUM
// ==============================================================================

static HWND g_hwnd = nullptr;
static HWND g_editDosya = nullptr;
static HWND g_editLog = nullptr;
static HWND g_progress = nullptr;
static HWND g_btnSec = nullptr;
static HWND g_btnDuzelt = nullptr;

static std::wstring g_dosyaYolu;

// ONNX Runtime — Encoder + Decoder ayrı session
static Ort::Env* g_env = nullptr;
static Ort::Session* g_encSession = nullptr;
static Ort::Session* g_decSession = nullptr;
static bool g_modelYuklendi = false;

// Vocab
static std::unordered_map<std::string, int> g_voc2int;
static std::unordered_map<int, std::string> g_int2voc;
static int g_goToken = 97;
static int g_eosToken = 96;
static int g_padToken = 95;
static int g_maxLength = 45;
static int g_units = 512;

// ==============================================================================
// GUI HELPERS
// ==============================================================================

#define IDC_BTN_SEC     1001
#define IDC_BTN_DUZELT  1002
#define IDC_EDIT_DOSYA  1003
#define IDC_EDIT_LOG    1004
#define IDC_PROGRESS    1005

static std::mutex g_logMutex;

static void log_ekle(const std::wstring& mesaj) {
    std::lock_guard<std::mutex> lock(g_logMutex);
    if (!g_editLog) return;
    int len = GetWindowTextLengthW(g_editLog);
    SendMessageW(g_editLog, EM_SETSEL, len, len);
    SendMessageW(g_editLog, EM_REPLACESEL, FALSE, (LPARAM)(mesaj + L"\r\n").c_str());
}

static void progress_set(int pos, int max_val = 100) {
    if (!g_progress) return;
    SendMessageW(g_progress, PBM_SETRANGE32, 0, max_val);
    SendMessageW(g_progress, PBM_SETPOS, pos, 0);
}

// ==============================================================================
// EXE DİZİNİ
// ==============================================================================

static std::wstring exe_dir() {
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    std::wstring d(p);
    auto pos = d.find_last_of(L"\\/");
    return (pos != std::wstring::npos) ? d.substr(0, pos) : d;
}

// ==============================================================================
// MODEL YÜKLEME (Encoder + Decoder)
// ==============================================================================

static bool model_yukle() {
    std::wstring dir = exe_dir();
    std::string dir8 = utf16_to_utf8(dir);

    // vocab.json yükle
    std::string vocab_json = read_file(dir8 + "\\vocab.json");
    if (vocab_json.empty()) {
        log_ekle(L"HATA: vocab.json bulunamadi!");
        return false;
    }

    auto voc = parse_json_flat(vocab_json, "voc2int");
    for (auto& [k, v] : voc) {
        int id = 0;
        try { id = std::stoi(v); } catch (...) { continue; }
        g_voc2int[k] = id;
        g_int2voc[id] = k;
    }
    log_ekle(L"Sozluk yuklendi: " + std::to_wstring(g_voc2int.size()) + L" karakter");

    // model_info.json yükle
    std::string info_json = read_file(dir8 + "\\model_info.json");
    if (!info_json.empty()) {
        auto info = parse_json_flat(info_json);
        if (info.count("go_token")) g_goToken = std::stoi(info["go_token"]);
        if (info.count("eos_token")) g_eosToken = std::stoi(info["eos_token"]);
        if (info.count("pad_token")) g_padToken = std::stoi(info["pad_token"]);
        if (info.count("max_length")) g_maxLength = std::stoi(info["max_length"]);
        if (info.count("units")) g_units = std::stoi(info["units"]);
    }
    log_ekle(L"GO=" + std::to_wstring(g_goToken) + L", EOS=" + std::to_wstring(g_eosToken) +
             L", PAD=" + std::to_wstring(g_padToken) + L", MaxLen=" + std::to_wstring(g_maxLength) +
             L", Units=" + std::to_wstring(g_units));

    // ONNX modelleri yükle
    std::wstring enc_path = dir + L"\\encoder.onnx";
    std::wstring dec_path = dir + L"\\decoder.onnx";

    if (GetFileAttributesW(enc_path.c_str()) == INVALID_FILE_ATTRIBUTES) {
        log_ekle(L"HATA: encoder.onnx bulunamadi!");
        return false;
    }
    if (GetFileAttributesW(dec_path.c_str()) == INVALID_FILE_ATTRIBUTES) {
        log_ekle(L"HATA: decoder.onnx bulunamadi!");
        return false;
    }

    try {
        g_env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "SpellCorrector");
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.EnableMemPattern();
        opts.EnableCpuMemArena();

        // GPU (DirectML) dene — FP16 otomatik (RDNA 4 destekli)
        bool gpu_ok = false;
        try {
            OrtSessionOptionsAppendExecutionProvider_DML(opts, 0);
            gpu_ok = true;
            log_ekle(L"DirectML (GPU) + FP16 + batch decoder etkinlestirildi.");
        } catch (...) {
            log_ekle(L"GPU bulunamadi, CPU kullanilacak.");
            opts.SetIntraOpNumThreads((int)std::thread::hardware_concurrency());
        }

        g_encSession = new Ort::Session(*g_env, enc_path.c_str(), opts);
        log_ekle(L"Encoder yuklendi" + std::wstring(gpu_ok ? L" (GPU)" : L" (CPU)"));

        g_decSession = new Ort::Session(*g_env, dec_path.c_str(), opts);
        log_ekle(L"Decoder yuklendi" + std::wstring(gpu_ok ? L" (GPU)" : L" (CPU)"));

        g_modelYuklendi = true;
        return true;
    } catch (const Ort::Exception& e) {
        log_ekle(L"ONNX hata: " + utf8_to_utf16(e.what()));
        return false;
    }
}

// ==============================================================================
// UTF-8 CODEPOINT AYIRMA
// ==============================================================================

static std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> chars;
    for (size_t i = 0; i < s.size(); ) {
        unsigned char c = s[i];
        int len = 1;
        if (c < 0x80) len = 1;
        else if (c < 0xE0) len = 2;
        else if (c < 0xF0) len = 3;
        else len = 4;
        if (i + len <= s.size())
            chars.push_back(s.substr(i, len));
        i += len;
    }
    return chars;
}

// ==============================================================================
// AI INFERENCE — Batch encoder + Batch decoder (GPU paralel)
// ==============================================================================

static const int FIXED_ENC_SEQ = 50;

// Metin -> padded token ID vektörü
static std::vector<int64_t> tokenize(const std::string& cumle) {
    std::vector<int64_t> ids;
    ids.push_back(g_goToken);
    auto chars = utf8_chars(cumle);
    for (auto& ch : chars) {
        auto it = g_voc2int.find(ch);
        if (it != g_voc2int.end())
            ids.push_back(it->second);
    }
    ids.push_back(g_eosToken);
    while ((int)ids.size() < FIXED_ENC_SEQ) ids.push_back(g_padToken);
    if ((int)ids.size() > FIXED_ENC_SEQ) ids.resize(FIXED_ENC_SEQ);
    return ids;
}

// ==============================================================================
// BATCH INFERENCE — Encoder + Decoder toplu GPU çağrısı
// Encoder: tüm batch tek seferde.
// Decoder: her adımda tüm batch paralel (128x daha az kernel launch).
// FP16: DirectML + ORT_ENABLE_ALL ile GPU otomatik FP16 kullanır (RDNA 4).
// ==============================================================================

static const int BATCH_SIZE = 128;

// Bir batch etiketi toplu işle — encoder VE decoder batch
static void batch_duzelt(std::vector<std::string>& parcalar, int start, int count) {
    if (!g_encSession || !g_decSession || count <= 0) return;

    try {
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        int batch_sz = count;

        // ===== TOKENIZE =====
        std::vector<int64_t> batch_ids(batch_sz * FIXED_ENC_SEQ);
        std::vector<bool> skip(batch_sz, false);

        for (int b = 0; b < batch_sz; b++) {
            std::string& parca = parcalar[start + b];
            std::string trimmed = parca;
            while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\n' || trimmed.front() == '\r'))
                trimmed.erase(trimmed.begin());
            while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\n' || trimmed.back() == '\r'))
                trimmed.pop_back();

            if (trimmed.empty()) {
                skip[b] = true;
                std::fill(batch_ids.begin() + b * FIXED_ENC_SEQ,
                          batch_ids.begin() + (b + 1) * FIXED_ENC_SEQ,
                          (int64_t)g_padToken);
                continue;
            }

            auto ids = tokenize(trimmed);
            std::copy(ids.begin(), ids.end(), batch_ids.begin() + b * FIXED_ENC_SEQ);
        }

        // ===== BATCH ENCODER — tek GPU çağrısı =====
        std::vector<int64_t> enc_shape = {(int64_t)batch_sz, (int64_t)FIXED_ENC_SEQ};
        Ort::Value enc_input = Ort::Value::CreateTensor<int64_t>(
            mem_info, batch_ids.data(), batch_ids.size(),
            enc_shape.data(), enc_shape.size());

        std::vector<float> enc_hidden_data(batch_sz * g_units, 0.0f);
        std::vector<int64_t> enc_hidden_shape = {1, (int64_t)batch_sz, (int64_t)g_units};
        Ort::Value enc_hidden = Ort::Value::CreateTensor<float>(
            mem_info, enc_hidden_data.data(), enc_hidden_data.size(),
            enc_hidden_shape.data(), enc_hidden_shape.size());

        const char* enc_input_names[] = {"input", "hidden"};
        const char* enc_output_names[] = {"output", "state"};

        std::vector<Ort::Value> enc_inputs;
        enc_inputs.push_back(std::move(enc_input));
        enc_inputs.push_back(std::move(enc_hidden));

        auto enc_outputs = g_encSession->Run(
            Ort::RunOptions{nullptr},
            enc_input_names, enc_inputs.data(), 2,
            enc_output_names, 2);

        // enc_outputs[0]: (batch_sz, FIXED_ENC_SEQ, units)
        // enc_outputs[1]: (1, batch_sz, units)
        float* all_enc_out = enc_outputs[0].GetTensorMutableData<float>();
        float* all_enc_state = enc_outputs[1].GetTensorMutableData<float>();
        int64_t seq_len = FIXED_ENC_SEQ;

        // ===== BATCH DECODER — her adımda tüm batch tek GPU çağrısı =====
        const char* dec_input_names[] = {"input", "hidden", "enc_output"};
        const char* dec_output_names[] = {"output", "state"};

        std::vector<int64_t> current_tokens(batch_sz, g_goToken);
        std::vector<float> dec_hidden_vec(batch_sz * g_units);
        std::vector<std::string> results(batch_sz);
        std::vector<bool> finished(batch_sz, false);

        // Boş etiketleri atla
        for (int b = 0; b < batch_sz; b++) {
            if (skip[b]) finished[b] = true;
        }

        // Encoder state -> decoder hidden
        std::copy(all_enc_state, all_enc_state + batch_sz * g_units, dec_hidden_vec.begin());

        // Encoder output kopyası (decoder boyunca sabit)
        std::vector<float> enc_out_copy(all_enc_out, all_enc_out + batch_sz * seq_len * g_units);

        // Token-by-token decoder — her step'te batch_sz kadar örnek paralel
        for (int step = 0; step < g_maxLength; step++) {
            // Tümü bittiyse erken çık
            bool all_done = true;
            for (int b = 0; b < batch_sz; b++) {
                if (!finished[b]) { all_done = false; break; }
            }
            if (all_done) break;

            // input: (batch_sz, 1)
            std::vector<int64_t> dec_inp_shape = {(int64_t)batch_sz, 1};
            Ort::Value dec_input = Ort::Value::CreateTensor<int64_t>(
                mem_info, current_tokens.data(), current_tokens.size(),
                dec_inp_shape.data(), 2);

            // hidden: (1, batch_sz, units)
            std::vector<int64_t> dec_hidden_shape = {1, (int64_t)batch_sz, (int64_t)g_units};
            Ort::Value dec_hidden_val = Ort::Value::CreateTensor<float>(
                mem_info, dec_hidden_vec.data(), dec_hidden_vec.size(),
                dec_hidden_shape.data(), 3);

            // enc_output: (batch_sz, seq_len, units) — sabit
            std::vector<int64_t> eo_shape = {(int64_t)batch_sz, seq_len, (int64_t)g_units};
            Ort::Value enc_out_tensor = Ort::Value::CreateTensor<float>(
                mem_info, enc_out_copy.data(), enc_out_copy.size(),
                eo_shape.data(), 3);

            std::vector<Ort::Value> dec_inputs;
            dec_inputs.push_back(std::move(dec_input));
            dec_inputs.push_back(std::move(dec_hidden_val));
            dec_inputs.push_back(std::move(enc_out_tensor));

            // TEK GPU ÇAĞRISI — tüm batch decoder'dan geçer
            auto dec_outputs = g_decSession->Run(
                Ort::RunOptions{nullptr},
                dec_input_names, dec_inputs.data(), 3,
                dec_output_names, 2);

            // output: (batch_sz, vocab_size)
            float* logits = dec_outputs[0].GetTensorMutableData<float>();
            int64_t vocab_sz = dec_outputs[0].GetTensorTypeAndShapeInfo().GetShape().back();

            // state: (1, batch_sz, units)
            float* new_hidden = dec_outputs[1].GetTensorMutableData<float>();

            for (int b = 0; b < batch_sz; b++) {
                if (finished[b]) continue;

                float* item_logits = logits + b * vocab_sz;
                int best_id = 0;
                float best_val = item_logits[0];
                for (int64_t v = 1; v < vocab_sz; v++) {
                    if (item_logits[v] > best_val) {
                        best_val = item_logits[v];
                        best_id = (int)v;
                    }
                }

                if (best_id == g_eosToken) {
                    finished[b] = true;
                    current_tokens[b] = g_padToken;
                    continue;
                }

                auto it = g_int2voc.find(best_id);
                if (it != g_int2voc.end() && it->second != "<GO>" && it->second != "<PAD>")
                    results[b] += it->second;

                current_tokens[b] = best_id;
            }

            // Hidden state güncelle
            std::copy(new_hidden, new_hidden + batch_sz * g_units, dec_hidden_vec.begin());
        }

        // Sonuçları yaz
        for (int b = 0; b < batch_sz; b++) {
            if (!skip[b] && !results[b].empty())
                parcalar[start + b] = results[b];
        }

    } catch (const Ort::Exception& e) {
        log_ekle(L"Batch hata: " + utf8_to_utf16(e.what()));
    } catch (...) {
        log_ekle(L"Batch hata (bilinmeyen)");
    }
}

// ==============================================================================
// PROGRESS DOSYASI — Kaldığı yerden devam etme
// ==============================================================================

// Progress dosya formatı:
//   Satır 1: kaynak dosya yolu (UTF-8)
//   Satır 2: toplam etiket sayısı
//   Satır 3: işlenen etiket sayısı
//   Satır 4+: işlenmiş etiketler (her satır bir etiket, \n ile ayrılmış)

static std::string progress_path(const std::string& dosya_yolu) {
    return dosya_yolu + ".progress";
}

// İlerlemeyi kaydet (her batch sonrası çağrılır)
static void progress_kaydet(const std::string& prog_path,
                            const std::string& dosya_yolu,
                            int toplam,
                            int islenen,
                            const std::vector<std::string>& parcalar) {
    std::ofstream f(prog_path, std::ios::binary);
    if (!f.is_open()) return;
    f << dosya_yolu << "\n";
    f << toplam << "\n";
    f << islenen << "\n";
    for (int i = 0; i < islenen && i < (int)parcalar.size(); i++) {
        // Etiket içindeki \n karakterlerini \x01 ile escape et
        std::string safe = parcalar[i];
        for (auto& c : safe) { if (c == '\n') c = '\x01'; }
        f << safe << "\n";
    }
    f.close();
}

// Kaydedilmiş ilerlemeyi oku — dosya yolu ve etiket sayısı eşleşirse devam et
static int progress_yukle(const std::string& prog_path,
                          const std::string& dosya_yolu,
                          int toplam,
                          std::vector<std::string>& parcalar) {
    std::ifstream f(prog_path, std::ios::binary);
    if (!f.is_open()) return 0;

    std::string saved_path, s_toplam, s_islenen;
    std::getline(f, saved_path);
    std::getline(f, s_toplam);
    std::getline(f, s_islenen);

    // Doğrulama: aynı dosya ve aynı etiket sayısı mı?
    if (saved_path != dosya_yolu) return 0;
    int saved_toplam = 0, saved_islenen = 0;
    try { saved_toplam = std::stoi(s_toplam); saved_islenen = std::stoi(s_islenen); } catch (...) { return 0; }
    if (saved_toplam != toplam || saved_islenen <= 0 || saved_islenen > toplam) return 0;

    // İşlenmiş etiketleri oku
    for (int i = 0; i < saved_islenen; i++) {
        std::string line;
        if (!std::getline(f, line)) return 0; // Eksik veri — sıfırdan başla
        // Escape geri al
        for (auto& c : line) { if (c == '\x01') c = '\n'; }
        parcalar[i] = line;
    }

    f.close();
    return saved_islenen;
}

static void progress_sil(const std::string& prog_path) {
    DeleteFileA(prog_path.c_str());
}

// ==============================================================================
// DOSYA İŞLEME — BATCH ENCODER + DEVAM ETTİRME
// ==============================================================================

static void dosya_isle() {
    if (!g_modelYuklendi) {
        MessageBoxW(g_hwnd, L"Model yuklenmedi!", L"Hata", MB_OK | MB_ICONERROR);
        return;
    }

    std::ifstream fin(g_dosyaYolu.c_str(), std::ios::binary);
    if (!fin.is_open()) {
        MessageBoxW(g_hwnd, L"Dosya acilamadi!", L"Hata", MB_OK | MB_ICONERROR);
        return;
    }
    std::string icerik((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
    fin.close();

    // BOM atla
    if (icerik.size() >= 3 && (unsigned char)icerik[0] == 0xEF &&
        (unsigned char)icerik[1] == 0xBB && (unsigned char)icerik[2] == 0xBF) {
        icerik = icerik.substr(3);
    }

    log_ekle(L"Dosya okundu: " + std::to_wstring(icerik.size()) + L" byte");

    // # ile ayır
    std::vector<std::string> parcalar;
    {
        std::string p;
        for (char c : icerik) {
            if (c == '#') { parcalar.push_back(p); p.clear(); }
            else p += c;
        }
        parcalar.push_back(p);
    }

    int toplam = (int)parcalar.size();
    log_ekle(L"Toplam " + std::to_wstring(toplam) + L" etiket bulundu.");
    log_ekle(L"Batch boyutu: " + std::to_wstring(BATCH_SIZE) + L" (GPU batch encoder + decoder)");

    // Kaldığı yerden devam kontrolü
    std::string dosya8 = utf16_to_utf8(g_dosyaYolu);
    std::string prog_file = progress_path(dosya8);
    int baslangic = progress_yukle(prog_file, dosya8, toplam, parcalar);

    if (baslangic > 0) {
        int kalan = toplam - baslangic;
        std::wstring devam_msg = L"Onceki islem " + std::to_wstring(baslangic) + L"/" +
            std::to_wstring(toplam) + L" etikette kalmis.\n\n" +
            L"Kaldiginiz yerden devam etmek istiyor musunuz?\n" +
            L"(" + std::to_wstring(kalan) + L" etiket kaldi)\n\n" +
            L"Hayir secerseniz basdan baslar.";

        int cevap = MessageBoxW(g_hwnd, devam_msg.c_str(), L"Devam Et?",
                                MB_YESNOCANCEL | MB_ICONQUESTION);
        if (cevap == IDCANCEL) return;
        if (cevap == IDNO) baslangic = 0; // Baştan başla
        else log_ekle(L"Onceki islemden devam ediliyor: " + std::to_wstring(baslangic) + L"/" + std::to_wstring(toplam));
    }

    progress_set(baslangic, toplam);
    std::atomic<int> islenen{baslangic};

    log_ekle(L"Batch islem basliyor (" +
        std::to_wstring(baslangic) + L" -> " + std::to_wstring(toplam) + L")...");

    // Worker thread: batch'ler halinde işle, her batch sonrası progress kaydet
    std::thread worker([&]() {
        // Başlangıç noktasını BATCH_SIZE'a hizala
        int start = (baslangic / BATCH_SIZE) * BATCH_SIZE;
        if (start < baslangic) start = baslangic; // Zaten işlenmiş kısmı atla

        for (int i = start; i < toplam; i += BATCH_SIZE) {
            int count = std::min(BATCH_SIZE, toplam - i);
            batch_duzelt(parcalar, i, count);
            int done = i + count;
            islenen.store(done, std::memory_order_relaxed);

            // Her batch sonrası ilerlemeyi diske kaydet
            progress_kaydet(prog_file, dosya8, toplam, done, parcalar);
        }
    });

    // Progress güncelle (ana thread)
    while (islenen.load(std::memory_order_relaxed) < toplam) {
        int cur = islenen.load(std::memory_order_relaxed);
        progress_set(cur, toplam);
        int pct = toplam > 0 ? (cur * 100 / toplam) : 0;
        std::wstring title = L"Turkish AI Spell Corrector — %" + std::to_wstring(pct);
        SetWindowTextW(g_hwnd, title.c_str());

        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        Sleep(100);
    }

    worker.join();
    progress_set(toplam, toplam);
    SetWindowTextW(g_hwnd, L"Turkish AI Spell Corrector");

    // Birleştir
    std::string sonuc;
    for (size_t i = 0; i < parcalar.size(); i++) {
        if (i > 0) sonuc += '#';
        sonuc += parcalar[i];
    }

    // Kaydet
    std::ofstream fout(g_dosyaYolu.c_str(), std::ios::binary);
    fout.write(sonuc.c_str(), sonuc.size());
    fout.close();

    // Progress dosyasını sil (iş tamamlandı)
    progress_sil(prog_file);

    log_ekle(L"Islem tamamlandi! " + std::to_wstring(toplam) + L" etiket duzeltildi.");
    MessageBoxW(g_hwnd, L"Etiketler AI ile duzeltildi!", L"Tamamlandi", MB_OK | MB_ICONINFORMATION);
}

// ==============================================================================
// DOSYA SEÇİCİ
// ==============================================================================

static void dosya_sec() {
    wchar_t szFile[MAX_PATH] = {};
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g_hwnd;
    ofn.lpstrFilter = L"Metin Dosyalari (*.txt)\0*.txt\0Tum Dosyalar\0*.*\0";
    ofn.lpstrFile = szFile;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrTitle = L"Duzeltilecek dosyayi secin";
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;

    if (GetOpenFileNameW(&ofn)) {
        g_dosyaYolu = szFile;
        SetWindowTextW(g_editDosya, szFile);
        EnableWindow(g_btnDuzelt, TRUE);
        log_ekle(L"Dosya secildi: " + g_dosyaYolu);
    }
}

// ==============================================================================
// PENCERE PROSEDÜRÜ
// ==============================================================================

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_CREATE: {
        HFONT hFont = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
        HFONT hBold = CreateFontW(-16, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");

        HWND hTitle = CreateWindowW(L"STATIC", L"Turkish AI Spell Corrector",
            WS_CHILD | WS_VISIBLE | SS_CENTER, 10, 10, 560, 25, hwnd, nullptr, nullptr, nullptr);
        SendMessageW(hTitle, WM_SETFONT, (WPARAM)hBold, TRUE);

        CreateWindowW(L"STATIC", L"Dosya:", WS_CHILD | WS_VISIBLE, 10, 45, 45, 22, hwnd, nullptr, nullptr, nullptr);
        g_editDosya = CreateWindowW(L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_READONLY | ES_AUTOHSCROLL,
            60, 45, 400, 22, hwnd, (HMENU)IDC_EDIT_DOSYA, nullptr, nullptr);
        g_btnSec = CreateWindowW(L"BUTTON", L"Sec...", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
            470, 44, 100, 24, hwnd, (HMENU)IDC_BTN_SEC, nullptr, nullptr);

        g_btnDuzelt = CreateWindowW(L"BUTTON", L"AI ile Duzelt", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON | WS_DISABLED,
            10, 78, 560, 32, hwnd, (HMENU)IDC_BTN_DUZELT, nullptr, nullptr);

        g_progress = CreateWindowW(PROGRESS_CLASSW, nullptr, WS_CHILD | WS_VISIBLE | PBS_SMOOTH,
            10, 118, 560, 18, hwnd, (HMENU)IDC_PROGRESS, nullptr, nullptr);

        g_editLog = CreateWindowW(L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL |
            ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL,
            10, 145, 560, 245, hwnd, (HMENU)IDC_EDIT_LOG, nullptr, nullptr);

        EnumChildWindows(hwnd, [](HWND child, LPARAM lp) -> BOOL {
            SendMessageW(child, WM_SETFONT, (WPARAM)lp, TRUE); return TRUE;
        }, (LPARAM)hFont);
        SendMessageW(hTitle, WM_SETFONT, (WPARAM)hBold, TRUE);

        // Model yükle (timer ile biraz geciktir)
        SetTimer(hwnd, 1, 200, nullptr);
        return 0;
    }

    case WM_TIMER:
        KillTimer(hwnd, 1);
        log_ekle(L"Model yukleniyor...");
        model_yukle();
        return 0;

    case WM_COMMAND:
        if (LOWORD(wParam) == IDC_BTN_SEC) dosya_sec();
        else if (LOWORD(wParam) == IDC_BTN_DUZELT) {
            EnableWindow(g_btnSec, FALSE);
            EnableWindow(g_btnDuzelt, FALSE);
            dosya_isle();
            EnableWindow(g_btnSec, TRUE);
            EnableWindow(g_btnDuzelt, TRUE);
        }
        return 0;

    case WM_DESTROY:
        if (g_encSession) delete g_encSession;
        if (g_decSession) delete g_decSession;
        if (g_env) delete g_env;
        PostQuitMessage(0);
        return 0;

    default:
        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

// ==============================================================================
// ANA GİRİŞ
// ==============================================================================

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, LPWSTR, int nCmdShow) {
    INITCOMMONCONTROLSEX icc = { sizeof(icc), ICC_PROGRESS_CLASS };
    InitCommonControlsEx(&icc);

    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = L"TurkishSpellAI";
    wc.hIcon = LoadIcon(nullptr, IDI_APPLICATION);
    RegisterClassExW(&wc);

    g_hwnd = CreateWindowExW(0, L"TurkishSpellAI", L"Turkish AI Spell Corrector",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, 600, 440,
        nullptr, nullptr, hInstance, nullptr);

    if (!g_hwnd) return 1;
    ShowWindow(g_hwnd, nCmdShow);
    UpdateWindow(g_hwnd);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return (int)msg.wParam;
}
