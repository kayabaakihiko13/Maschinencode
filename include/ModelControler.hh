#ifndef __MODEL_CONTROLER_HH
#define __MODEL_CONTROLER_HH

#include "oatpp/web/server/HttpRequestHandler.hpp"
#include "oatpp/web/protocol/http/outgoing/ResponseFactory.hpp"
#include "oatpp/core/macro/codegen.hpp"
#include "oatpp/parser/json/mapping/ObjectMapper.hpp"
#include "oatpp/core/data/mapping/type/Object.hpp"

#include <hdf5.h>
#include <chrono>
#include <vector>
#include <string>
#include <memory>
#include <iostream>
#include <cmath> 


struct RidgeModel
{
    std::vector<double> coeff;
    double intercept = 0.0;
    size_t featureCount = 0;
};

#include OATPP_CODEGEN_BEGIN(DTO)

class PredictReqDTO: public oatpp::DTO {
    DTO_INIT(PredictReqDTO, DTO)
    DTO_FIELD(Vector<Float64>, features);  
};

class PredictResDTO: public oatpp::DTO {
    DTO_INIT(PredictResDTO, DTO)
    DTO_FIELD(String, status);
    DTO_FIELD(Float64, diabetes_level);
    DTO_FIELD(String, message);
    DTO_FIELD(Float64, processing_time_ms);
};

class ErrorMsgDTO: public oatpp::DTO {
    DTO_INIT(ErrorMsgDTO, DTO)
    DTO_FIELD(String, status);
    DTO_FIELD(String, error);
    DTO_FIELD(String, message);
};

#include OATPP_CODEGEN_END(DTO)

class DiabetesPredictHandler : public oatpp::web::server::HttpRequestHandler {
private:
    RidgeModel m_model; 
    std::shared_ptr<oatpp::parser::json::mapping::ObjectMapper> m_jsonMapper;
    bool m_modelLoaded = false;
    std::string m_errorMessage;

    bool validateFeatures(const std::vector<double>& features, std::string& errorMsg) {
        if (features.empty()) {
            errorMsg = "Features array cannot be empty";
            return false;
        }
        if (features.size() != m_model.featureCount) {
            errorMsg = "Expected " + std::to_string(m_model.featureCount) + 
                      " features but got " + std::to_string(features.size());
            return false;
        }
        
        for (size_t i = 0; i < features.size(); ++i) {
            if (std::isnan(features[i]) || std::isinf(features[i])) {
                errorMsg = "Invalid feature value at index " + std::to_string(i);
                return false;
            }
        }
        return true;
    }

    double predictDiabetes(const std::vector<double>& features, const RidgeModel& model) {
        double prediction = model.intercept;
        for (size_t i = 0; i < features.size(); ++i) {
            prediction += features[i] * model.coeff[i];
        }
        return prediction;
    }

    bool loadModelFromHDF5(const std::string& modelPath) {
        hid_t file_id = H5Fopen(modelPath.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (file_id < 0) {
            m_errorMessage = "Failed to open HDF5 file: " + modelPath;
            OATPP_LOGE("HDF5", "%s", m_errorMessage.c_str());
            return false;
        }

        hid_t coef_dataset_id = H5Dopen2(file_id, "coefficients", H5P_DEFAULT);
        if (coef_dataset_id < 0) {
            m_errorMessage = "Dataset 'coefficients' not found in HDF5 file";
            OATPP_LOGE("HDF5", "%s", m_errorMessage.c_str());
            H5Fclose(file_id);
            return false;
        }

        hid_t coef_space_id = H5Dget_space(coef_dataset_id);
        hsize_t coef_dims[2];
        int ndims = H5Sget_simple_extent_dims(coef_space_id, coef_dims, NULL);
        
        if (ndims == 1) {
            m_model.featureCount = coef_dims[0];
        } else if (ndims == 2) {
            m_model.featureCount = coef_dims[1];
        } else {
            m_errorMessage = "Unsupported coefficients dimension";
            H5Sclose(coef_space_id);
            H5Dclose(coef_dataset_id);
            H5Fclose(file_id);
            return false;
        }
        
        m_model.coeff.resize(m_model.featureCount);
        H5Dread(coef_dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_model.coeff.data());
        
        H5Sclose(coef_space_id);
        H5Dclose(coef_dataset_id);

        hid_t intercept_dataset_id = H5Dopen2(file_id, "intercept", H5P_DEFAULT);
        if (intercept_dataset_id >= 0) {
            H5Dread(intercept_dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &m_model.intercept);
            H5Dclose(intercept_dataset_id);
        } else {
            m_model.intercept = 0.0;
            OATPP_LOGW("HDF5", "No intercept found, using 0.0");
        }

        H5Fclose(file_id);
        
        OATPP_LOGI("HDF5", "Model loaded successfully: %d features, intercept=%.4f", 
                   m_model.featureCount, m_model.intercept);
        return true;
    }

    std::shared_ptr<OutgoingResponse> createErrorResponse(const std::string& errorMsg, int statusCode = 400) {
        auto errorResponse = ErrorMsgDTO::createShared();
        errorResponse->status = "error";
        errorResponse->error = "prediction_failed";
        errorResponse->message = errorMsg;
        
        oatpp::String jsonText = m_jsonMapper->writeToString(errorResponse);

        std::shared_ptr<OutgoingResponse> response;
        switch(statusCode) {
            case 400:
                response = ResponseFactory::createResponse(Status::CODE_400, jsonText);
                break;
            case 500:
                response = ResponseFactory::createResponse(Status::CODE_500, jsonText);
                break;
            default:
                response = ResponseFactory::createResponse(Status::CODE_400, jsonText);
        }
        
        response->putHeader("Content-Type", "application/json");
        return response;
    }

public:
    DiabetesPredictHandler(const std::string& modelPath) 
        : m_jsonMapper(oatpp::parser::json::mapping::ObjectMapper::createShared()) {
        
        m_modelLoaded = loadModelFromHDF5(modelPath);
        
        if (!m_modelLoaded) {
            OATPP_LOGE("INIT", "Failed to load model: %s", m_errorMessage.c_str());
        }
    }

    std::shared_ptr<OutgoingResponse> handle(const std::shared_ptr<IncomingRequest>& req) override {
        auto start = std::chrono::high_resolution_clock::now();
        
        if (!m_modelLoaded) {
            return createErrorResponse("Model not loaded: " + m_errorMessage, 500);
        }

        auto body = req->readBodyToString();
        if (!body || body->empty()) {
            return createErrorResponse("Request body is empty", 400);
        }

        oatpp::String bodyStr = body;
        
        auto requestDto = m_jsonMapper->readFromString<oatpp::Object<PredictReqDTO>>(bodyStr);
        if (!requestDto) {
            return createErrorResponse("Invalid JSON format", 400);
        }

        auto featuresVector = requestDto->features;  // ✅ Sesuai dengan DTO
        if (!featuresVector) {
            return createErrorResponse("Missing 'features' field in request", 400);
        }

        std::vector<double> features;
        features.reserve(featuresVector->size());
        for (const auto& val : *featuresVector) {
            features.push_back(val);
        }

        std::string validationError;
        if (!validateFeatures(features, validationError)) {
            return createErrorResponse(validationError, 400);
        }

        double hasil_prediksi = predictDiabetes(features, m_model);

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        double processingTimeMs = duration.count() / 1000.0;

        auto responseBody = PredictResDTO::createShared();
        responseBody->status = "success";
        responseBody->diabetes_level = hasil_prediksi;
        responseBody->message = "Prediction completed successfully";
        responseBody->processing_time_ms = processingTimeMs;

        oatpp::String jsonText = m_jsonMapper->writeToString(responseBody);
        
        OATPP_LOGI("Performance", "Prediction completed in %.3f ms", processingTimeMs);

        auto response = ResponseFactory::createResponse(Status::CODE_200, jsonText);
        response->putHeader("Content-Type", "application/json");
        response->putHeader("Access-Control-Allow-Origin", "*");
        response->putHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
        
        return response;
    }
};

#endif