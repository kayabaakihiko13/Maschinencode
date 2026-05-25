#include <hdf5.h>
#include <iostream>
#include <vector>
#include <string>

// buatkan struktur tipe data untuk menambpung parameter model rigde
struct RidgeModel{
    std::vector<double> coeff;
    double intercept = 0.0f;   
};

// make function for laad model ridge
bool loadRidgeModel(const std::string& filePath,RidgeModel& model){
    // read file
    hid_t file_id = H5Fopen(filePath.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    // validasi output apakah udah berhasil
    if(file_id <0){
        std::cerr<<"[X] Gagal membuka file: "<<filePath<<"\n";
        return false;
    }
    // setelah membaca file h5 mari membaca coefficient nya
    hid_t coef_dataset_id = H5Dopen2(file_id,"coefficients",H5P_DEFAULT);
    if(coef_dataset_id >=0){
        model.coeff.resize(10); // value nya 10 karena fitur nya ada 10
        H5Dread(coef_dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, model.coeff.data());
        H5Dclose(coef_dataset_id);
    }else{
        std::cerr<<"[X] Dataset 'coefficients' tidak ditemukan!\n";
        H5Fclose(file_id);
        return false;
    }

    // baca dataset 'intercept' (bias)
    hid_t intercept_dataset_id = H5Dopen2(file_id, "intercept", H5P_DEFAULT);
    if (intercept_dataset_id >= 0) {
        H5Dread(intercept_dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &model.intercept);
        H5Dclose(intercept_dataset_id);
    } else {
        std::cerr << "[X] Dataset 'intercept' tidak ditemukan!\n";
        H5Fclose(file_id);
        return false;
    }
    // setelah itu mari ditutup
    H5Fclose(file_id);
    return true;
}

// float modular
double predictDiabetes(const std::vector<double>&features,const RidgeModel& model){
    if(features.size() != model.coeff.size()){
        std::cerr<<"! Peringatan: Jumlah fitur input tidak cocok dengan bobot";
    }
    double prediction = model.intercept;
    for (size_t i = 0; i < features.size(); ++i) {
        prediction += features[i] * model.coeff[i];
    }
    return prediction;
}

int main() {
    // path untuk file nya
    const std::string model_path = "models/ridge_model.h5";
    RidgeModel ridge;
    // validatation
    if(!loadRidgeModel(model_path,ridge)) {return 1;}
    std::cout << "[V] Model Ridge (Weights & Bias) berhasil dimuat dari HDF5!\n";
    std::cout << "-> Nilai Intercept (Bias): " << ridge.intercept << "\n\n";
    std::vector<double> data_pasien = {
        0.0380,  // age
        0.0000,  // sex (perempuan)
        0.0616,  // bmi
        0.0218,  // bp
       -0.0442,  // s1
       -0.0348,  // s2
       -0.0434,  // s3
       -0.0025,  // s4
        0.0199,  // s5
       -0.0176   // s6
    };

    // Hitung hasil prediksi tingkat perkembangan penyakit
    double hasil_prediksi = predictDiabetes(data_pasien, ridge);

    // Tampilkan hasil akhir
    std::cout << "===============================\n";
    std::cout << "     HASIL PREDIKSI DI C++     \n";
    std::cout << "===============================\n";
    std::cout << "Tingkat diabetes pasien: " << hasil_prediksi << "\n";
    return 0;
}
