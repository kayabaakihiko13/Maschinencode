# 🏥 Implementasi Model Pembelajaran Mesin (ML) Berbasis C++ untuk Prediksi Diabetes

Proyek ini mendemonstrasikan alur kerja (*end-to-end pipeline*) pemodelan prediksi perkembangan penyakit diabetes menggunakan **Dataset Diabetes Scikit-Learn**. Eksperimen dan analisis data dilakukan menggunakan Python di Jupyter Notebook, sedangkan mesin prediksi (*inference engine*) diimplementasikan dari nol menggunakan bahasa **C++** demi performa yang cepat dan ringan.

---

## 🏗️ Arsitektur Proyek

```text
📂 Implement-ML-in-CPP
├── 📂 build                   # Folder output hasil kompilasi CMake
├── 📂 models                  # Tempat penyimpanan parameter model
│   └── ridge_model.h5         # Parameter bobot & bias model Ridge (HDF5)
├── 📂 notebooks               # Folder eksperimen Python
│   ├── .venv                  # Lingkungan virtual diisolasi oleh uv
│   ├── pyproject.toml         # Manajemen paket uv
│   └── eksplorasi.ipynb       # Notebook analisis & pelatihan model
├── 📂 src                     # Kode sumber aplikasi C++
│   └── main.cc                # Kode utama inferensi C++
├── CMakeLists.txt             # Konfigurasi build sistem CMake
└── vcpkg.json                 # Manajemen library HDF5 C++ via vcpkg
```

---

## 📈 Tahap 1: Eksperimen & Analisis (Python)

### 1. Prapemrosesan Data Selektif
Dataset Diabetes bawaan Scikit-Learn aslinya telah melalui proses penyamaan skala rata-rata (*mean-centered*). Namun, untuk memaksimalkan performa algoritma berbasis linear, fitur numerik diproses kembali menggunakan `StandardScaler`. 

Fitur **`sex` (Gender)** dilindungi dari proses standardisasi karena bertipe kategorikal biner agar nilainya tidak rusak menjadi pecahan desimal acak.

```python
# Menghapus skala biner bawaan sklearn ke nilai murninya
X_train['sex'] = np.where(X_train['sex'] < 0, 0, 1)
X_test['sex'] = np.where(X_test['sex'] < 0, 0, 1)

# Standardisasi eksklusif hanya untuk kolom numerik
kolom_numerik = [col for col in X_train.columns if col != 'sex']
scaler = StandardScaler()

X_train_scaled[kolom_numerik] = scaler.fit_transform(X_train[kolom_numerik])
X_test_scaled[kolom_numerik] = scaler.transform(X_test[kolom_numerik])
```

### 2. Optimasi Hyperparameter & Perbandingan Performa
Pencarian nilai parameter penalti terbaik (`alpha`) dilakukan secara otomatis menggunakan metode `GridSearchCV` dengan skema *5-Fold Cross-Validation*. Berikut adalah ringkasan hasil evaluasi skor $R^2$ pada data pengujian (*test set*):


| Model Matematika | Parameter Optimal (`alpha`) | Skor $R^2$ (Akurasi) | Status |
| :--- | :---: | :---: | :---: |
| **Linear Regression (Dasar)** | — | 45.26% | Nilai Acuan |
| **Ridge Regression** | `0.1` | 46.09% | **Diekspor ke C++** |
| **Lasso Regression** | `0.1` | **47.19%** | Skor Tertinggi |

* **Analisis Gejala (Explainable):** Lasso mencetak akurasi tertinggi karena memiliki karakteristik *L1 Regularization* yang mampu memangkas bobot fitur pengganggu (*noise*) menjadi tepat nol (`0`), seperti pada fitur `age`, `s2`, dan `s4`. Sementara Ridge dipilih sebagai kandidat uji coba porting C++ dengan nilai bobot yang stabil.

---

## ⚙️ Tahap 2: Produksi & Inferensi (C++)

### 1. Struktur Kode Program (`src/main.cc`)
Aplikasi C++ membaca file biner parameter `.h5` menggunakan C API asli dari `<hdf5.h>`. Seluruh tipe data wajib menggunakan presisi ganda **`double` (64-bit)** untuk menghindari kegagalan memori *Heap Corruption* akibat luapan data dari ukuran `float` (32-bit).

```cpp
#include <hdf5.h>
#include <iostream>
#include <vector>
#include <string>

struct RidgeModel {
    std::vector<double> coeff;
    double intercept = 0.0;
};

// Memuat parameter model dari file biner HDF5
bool loadRidgeModel(const std::string& filePath, RidgeModel& model) {
    hid_t file_id = H5Fopen(filePath.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) return false;

    // Membaca array weights (10 dimensi)
    hid_t coef_dataset_id = H5Dopen2(file_id, "coefficients", H5P_DEFAULT);
    model.coeff.resize(10);
    H5Dread(coef_dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, model.coeff.data());
    H5Dclose(coef_dataset_id);

    // Membaca nilai bias tunggal
    hid_t intercept_dataset_id = H5Dopen2(file_id, "intercept", H5P_DEFAULT);
    H5Dread(intercept_dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &model.intercept);
    H5Dclose(intercept_dataset_id);

    H5Fclose(file_id);
    return true;
}

// Menghitung prediksi matematika linear: y = (X * W) + Bias
double predictDiabetes(const std::vector<double>& features, const RidgeModel& model) {
    double prediction = model.intercept;
    for (size_t i = 0; i < features.size(); ++i) {
        prediction += features[i] * model.coeff[i];
    }
    return prediction;
}

int main() {
    RidgeModel ridge;
    if (!loadRidgeModel("models/ridge_model.h5", ridge)) return 1;

    std::cout << "[V] Model Ridge berhasil dimuat dari HDF5!\n";
    std::cout << "-> Nilai Intercept (Bias): " << ridge.intercept << "\n\n";

    // Data Pasien (Fitur numerik ter-scale, fitur gender biner utuh)
    std::vector<double> data_pasien = {0.0380, 0.0000, 0.0616, 0.0218, -0.0442, -0.0348, -0.0434, -0.0025, 0.0199, -0.0176};
    
    double hasil = predictDiabetes(data_pasien, ridge);
    std::cout << "=== HASIL PREDIKSI DI C++ ===\nTingkat diabetes pasien: " << hasil << "\n";
    return 0;
}
```

### 2. Konfigurasi Proyek (`CMakeLists.txt`)
Menggunakan konsep *Modern CMake* dengan target tautan otomatis dari manajer paket `vcpkg`.

```cmake
cmake_minimum_required(VERSION 3.15)
project(ShibuyaRin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Mencari dependensi library HDF5 di komputer via vcpkg
find_package(HDF5 REQUIRED COMPONENTS C)

add_executable(implementation src/main.cc)
target_link_libraries(implementation PRIVATE HDF5::HDF5)

# Otomatis menyalin file model ke folder build saat proses kompilasi
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/ridge_model.h5")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/models/ridge_model.h5" 
        "${CMAKE_CURRENT_BINARY_DIR}/models/ridge_model.h5" 
        COPYONLY
    )
endif()
```

---

## 🛠️ Panduan Menjalankan Proyek

### Prasyarat Sistem
* Kompiler C++ mendukung standar C++17 (`gcc`, `clang`, atau `MSVC`).
* CMake versi minimal 3.15.
* Library HDF5 yang terpasang melalui vcpkg (`vcpkg install hdf5`).

### Kompilasi dan Eksekusi Aplikasi
Jalankan instruksi berikut secara berurutan pada terminal komputer Anda:

```bash
# 1. Masuk ke direktori proyek dan buat folder build
mkdir build
cd build

# 2. Sinkronisasi CMake dengan file toolchain milik vcpkg Anda
cmake -DCMAKE_TOOLCHAIN_FILE="C:/vcpkg/scripts/buildsystems/vcpkg.cmake" ..

# 3. Lakukan proses kompilasi kode program
cmake --build . --config Release

# 4. Jalankan aplikasi hasil build
# Untuk Windows:
.\Release\implementation.exe
# Untuk Linux / macOS:
./implementation
```

---

## 🎯 Verifikasi Output Terminal
Hasil eksekusi program C++ berhasil melakukan pemuatan memori biner dan kalkulasi persamaan matriks secara sinkron dengan hasil Python tanpa *loss data*:

```text
[V] Model Ridge (Weights & Bias) berhasil dimuat dari HDF5!
-> Nilai Intercept (Bias): 151.459

===============================
     HASIL PREDIKSI DI C++     
===============================
Tingkat diabetes pasien: 213.193
```
