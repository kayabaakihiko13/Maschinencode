#include <iostream>
#include "oatpp/web/server/HttpConnectionHandler.hpp"
#include "oatpp/network/tcp/server/ConnectionProvider.hpp"
#include "oatpp/network/Server.hpp"

// Include controller dan model yang kamu buat
#include "ModelControler.hh" 



void runServer() {
    // 1. Buat komponen Router untuk memetakan URL
    auto router = oatpp::web::server::HttpRouter::createShared();

    // 2. Tentukan lokasi path file model HDF5 kamu
    std::string modelPath = "models/ridge_model.h5";

    // 3. Inisialisasi handler dengan memberikan path model
    auto diabetesHandler = std::make_shared<DiabetesPredictHandler>(modelPath);

    // 4. Daftarkan handler ke router dengan metode POST dan endpoint '/api/predict'
    router->route("POST", "/api/predict", diabetesHandler);
    
    // Tambahkan juga rute OPTIONS jika ingin mendukung CORS (untuk frontend Vue.js/React nanti)
    router->route("OPTIONS", "/api/predict", diabetesHandler);

    // 5. Konfigurasi Connection Handler dan Provider
    auto connectionHandler = oatpp::web::server::HttpConnectionHandler::createShared(router);
    auto connectionProvider = oatpp::network::tcp::server::ConnectionProvider::createShared(
        {"0.0.0.0", 8000, oatpp::network::Address::IP_4}
    );

    // 6. Jalankan Server Oatpp
    oatpp::network::Server server(connectionProvider, connectionHandler);
    
    std::cout << "\n=============================================" << std::endl;
    std::cout << " [V] Diabetes Predict Server berjalan di port 8000" << std::endl;
    std::cout << " [V] Endpoint: POST http://localhost:8000/api/predict" << std::endl;
    std::cout << "=============================================\n" << std::endl;

    server.run();
}

int main() {
    // Inisialisasi environment dasar Oatpp
    oatpp::base::Environment::init();

    try {
        // Jalankan server
        runServer();
    } catch (const std::exception& e) {
        std::cerr << "[X] Server error: " << e.what() << std::endl;
    }

    // Hancurkan environment Oatpp sebelum keluar program
    oatpp::base::Environment::destroy();
    return 0;
}