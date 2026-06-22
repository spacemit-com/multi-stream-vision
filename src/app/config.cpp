#include "config.h"
#include "utils/logger.h"
#include <fstream>

bool Config::load(const std::string &path)
{
    try {
        YAML::Node root = YAML::LoadFile(path);

        // Streams
        if (auto node = root["streams"]) {
            streams_.layout = node["layout"].as<int>(9);
            if (node["sources"]) {
                streams_.sources.clear();
                for (const auto &src : node["sources"]) {
                    streams_.sources.push_back(src.as<std::string>());
                }
            }
        }

        // Model
        if (auto node = root["model"]) {
            model_.id = node["id"].as<std::string>("yolov8n");
            model_.configDir = node["config_dir"].as<std::string>("");
            model_.cacheDir = node["cache_dir"].as<std::string>("~/.cache/models/vision");
            model_.confThreshold = node["conf_threshold"].as<float>(0.25f);
            model_.iouThreshold = node["iou_threshold"].as<float>(0.45f);
        }

        // Inference
        if (auto node = root["inference"]) {
            inference_.numThreads = node["num_threads"].as<int>(8);
            inference_.numSessions = node["num_sessions"].as<int>(4);
            inference_.intraThreads = node["intra_threads"].as<int>(2);
            inference_.skipFrames = node["skip_frames"].as<int>(0);
            inference_.queueSize = node["queue_size"].as<int>(2);
            inference_.inferFps = node["infer_fps"].as<int>(0);
            if (node["providers"]) {
                inference_.providers.clear();
                for (const auto &p : node["providers"]) {
                    inference_.providers.push_back(p.as<std::string>());
                }
            }
        }

        // Preprocess
        if (auto node = root["preprocess"]) {
            preprocess_.imageWidth = node["image_size"][0].as<int>(640);
            preprocess_.imageHeight = node["image_size"][1].as<int>(640);
            preprocess_.pixelFormat = node["pixel_format"].as<std::string>("RGB");
            preprocess_.normalize = node["normalize"].as<bool>(true);
            preprocess_.letterbox = node["letterbox"].as<bool>(true);
            if (node["mean"]) {
                preprocess_.mean.clear();
                for (const auto &v : node["mean"]) {
                    preprocess_.mean.push_back(v.as<float>());
                }
            }
            if (node["std"]) {
                preprocess_.std.clear();
                for (const auto &v : node["std"]) {
                    preprocess_.std.push_back(v.as<float>());
                }
            }
            if (node["letterbox_color"]) {
                preprocess_.letterboxColor.clear();
                for (const auto &v : node["letterbox_color"]) {
                    preprocess_.letterboxColor.push_back(v.as<int>());
                }
            }
        }

        // Postprocess
        if (auto node = root["postprocess"]) {
            postprocess_.nmsType = node["nms_type"].as<std::string>("standard");
            postprocess_.maxDetections = node["max_detections"].as<int>(100);
            postprocess_.minBoxSize = node["min_box_size"].as<int>(10);
            if (node["class_filter"]) {
                postprocess_.classFilter.clear();
                for (const auto &v : node["class_filter"]) {
                    postprocess_.classFilter.push_back(v.as<int>());
                }
            }
            if (auto tracker = node["tracker"]) {
                postprocess_.trackerEnabled = tracker["enabled"].as<bool>(false);
                postprocess_.trackerType = tracker["type"].as<std::string>("bytetrack");
                postprocess_.trackerMaxAge = tracker["max_age"].as<int>(30);
                postprocess_.trackerMinHits = tracker["min_hits"].as<int>(3);
            }
        }

        // Display
        if (auto node = root["display"]) {
            display_.mode = node["mode"].as<std::string>("video");
            display_.fpsOverlay = node["fps_overlay"].as<bool>(true);
            display_.drawDetections = node["draw_detections"].as<bool>(true);
            display_.bboxThickness = node["bbox_thickness"].as<int>(2);
            display_.labelFontSize = node["label_font_size"].as<int>(14);
            display_.colorPalette = node["color_palette"].as<std::string>("default");
        }

        // Performance
        if (auto node = root["performance"]) {
            performance_.decodeFps = node["decode_fps"].as<int>(30);
            performance_.displayFps = node["display_fps"].as<int>(25);
            performance_.statsIntervalMs = node["stats_interval_ms"].as<int>(1000);
        }

        LOG_INFO("Config loaded from: " + path);
        return true;

    } catch (const std::exception &e) {
        LOG_ERROR("Failed to load config: " + std::string(e.what()));
        return false;
    }
}

bool Config::save(const std::string &path) const
{
    try {
        YAML::Emitter out;
        out << YAML::BeginMap;

        // Streams
        out << YAML::Key << "streams" << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "layout" << YAML::Value << streams_.layout;
        out << YAML::Key << "sources" << YAML::Value << YAML::BeginSeq;
        for (const auto &s : streams_.sources) {
            out << s;
        }
        out << YAML::EndSeq;
        out << YAML::EndMap;

        // Model
        out << YAML::Key << "model" << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "id" << YAML::Value << model_.id;
        out << YAML::Key << "conf_threshold" << YAML::Value << model_.confThreshold;
        out << YAML::Key << "iou_threshold" << YAML::Value << model_.iouThreshold;
        out << YAML::EndMap;

        out << YAML::EndMap;

        std::ofstream fout(path);
        fout << out.c_str();
        return true;
    } catch (const std::exception &e) {
        LOG_ERROR("Failed to save config: " + std::string(e.what()));
        return false;
    }
}
