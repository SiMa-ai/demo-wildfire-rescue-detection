/**
 * @example yolo26-fire-rescue.cpp
 * Fire-rescue spotter: boxes people and animals green when away from fire and red when in or near
 * it. Two YOLO26 models run on every frame: one finds people and animals, the other finds fire. The
 * annotated video and per-frame results stream to Insight.
 *
 * Usage: yolo26-fire-rescue [--config <path>] [--validate-config-only]
 */
#include "neat.h"
#include "neat/node_groups.h"
#include "neat/nodes.h"
#include <nodes/io/MetadataSender.h>

#include "utils/scene_api.cpp"
#include "support/runtime/config_utils.h"
#include "support/runtime/example_utils.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using sima_examples::time_ms;
using namespace yolo26_fire_rescue;

namespace {

constexpr int kLetterboxPad = 114;
constexpr int kPullTimeoutMs = 5000;
constexpr std::size_t kDecodeSlots = 8;

struct Config {
  std::string life_model_path;
  std::string life_labels_path;
  std::vector<std::string> life_classes;
  std::string hazard_model_path;
  std::string hazard_labels_path;
  std::string source_type = "video_file";
  std::string video_path;
  bool loop = false;
  std::string rtsp_url;
  std::string rtsp_codec = "h264";
  bool rtsp_tcp = true;
  int rtsp_latency_ms = 200;
  double life_score_threshold = 0.20;
  double hazard_score_threshold = 0.15;
  double nms_iou = 0.60;
  int max_detections = 100;
  double high_score_threshold = 0.40;
  double match_iou_threshold = 0.20;
  double max_center_distance = 1.5;
  int max_missing_frames = 15;
  int min_confirmed_hits = 3;
  double near_distance = 0.75;
  double lookahead_s = 3.0;
  std::string output_dir = "output";
  int save_every = 0;
  std::string insight_host;
  int insight_channel = 0;
  int insight_video_port = 9000;
  int insight_metadata_port = 9100;
  int insight_bitrate_kbps = 4000;
  int frames = 0;
  bool realtime = true;
  bool profile = false;
};

std::string lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

void require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void require_unit_interval(double value, const std::string& name) {
  require(std::isfinite(value) && value >= 0.0 && value <= 1.0, name + " must be between 0 and 1");
}

void validate_config(const Config& cfg) {
  require(!cfg.life_model_path.empty(), "models.life.path must be set");
  require(!cfg.life_labels_path.empty(), "models.life.labels must be set");
  require(!cfg.hazard_model_path.empty(), "models.hazard.path must be set");
  require(!cfg.hazard_labels_path.empty(), "models.hazard.labels must be set");
  require(!cfg.life_classes.empty(), "models.life.classes must name at least one label");
  require(cfg.source_type == "video_file" || cfg.source_type == "rtsp",
          "source.type must be video_file or rtsp");
  require(cfg.source_type != "video_file" || !cfg.video_path.empty(),
          "source.video_path must be set when source.type is video_file");
  require(cfg.source_type != "rtsp" || !cfg.rtsp_url.empty(),
          "source.rtsp.url must be set when source.type is rtsp");
  require(cfg.rtsp_codec == "h264" || cfg.rtsp_codec == "h265",
          "source.rtsp.codec must be h264 or h265");
  require(cfg.rtsp_latency_ms >= 0, "source.rtsp.latency_ms must be >= 0");
  require_unit_interval(cfg.life_score_threshold, "detection.life_score_threshold");
  require_unit_interval(cfg.hazard_score_threshold, "detection.hazard_score_threshold");
  require_unit_interval(cfg.nms_iou, "detection.nms_iou");
  require_unit_interval(cfg.match_iou_threshold, "tracking.match_iou_threshold");
  require(std::isfinite(cfg.high_score_threshold) &&
              cfg.high_score_threshold >= cfg.life_score_threshold &&
              cfg.high_score_threshold <= 1.0,
          "tracking.high_score_threshold must be in [detection.life_score_threshold, 1]");
  require(cfg.max_detections >= 1, "detection.max_detections must be >= 1");
  require(std::isfinite(cfg.max_center_distance) && cfg.max_center_distance >= 0.0,
          "tracking.max_center_distance must be >= 0");
  require(cfg.max_missing_frames >= 0, "tracking.max_missing_frames must be >= 0");
  require(cfg.min_confirmed_hits >= 1, "tracking.min_confirmed_hits must be >= 1");
  require(std::isfinite(cfg.near_distance) && cfg.near_distance >= 0.0,
          "danger.near_distance must be >= 0");
  require(std::isfinite(cfg.lookahead_s) && cfg.lookahead_s >= 1.0 && cfg.lookahead_s <= 10.0,
          "danger.lookahead_s must be between 1 and 10");
  require(!cfg.output_dir.empty(), "output.dir must be set");
  require(cfg.save_every >= 0, "output.save_every must be >= 0");
  require(!cfg.insight_host.empty() && cfg.insight_host.front() != '<',
          "output.insight.host must be set to the Insight host address");
  require(cfg.insight_channel >= 0, "output.insight.channel must be >= 0");
  for (const auto& [name, port] :
       {std::pair<std::string, int>{"video_port", cfg.insight_video_port},
        {"metadata_port", cfg.insight_metadata_port}}) {
    require(port + cfg.insight_channel >= 1 && port + cfg.insight_channel <= 65535,
            "output.insight." + name + " plus channel must be a UDP port between 1 and 65535");
  }
  require(cfg.insight_video_port != cfg.insight_metadata_port,
          "output.insight.video_port and metadata_port must differ");
  require(cfg.insight_bitrate_kbps >= 1, "output.insight.bitrate_kbps must be >= 1");
  require(cfg.frames >= 0, "runtime.frames must be >= 0");
}

Config load_config(const fs::path& path) {
  const auto raw = sima_examples::ScalarConfig::load(path);
  Config cfg;
  cfg.life_model_path = raw.string_or("models.life.path", "");
  cfg.life_labels_path = raw.string_or("models.life.labels", "");
  cfg.life_classes = read_yaml_list(path, {"models", "life", "classes"});
  cfg.hazard_model_path = raw.string_or("models.hazard.path", "");
  cfg.hazard_labels_path = raw.string_or("models.hazard.labels", "");
  cfg.source_type = raw.string_or("source.type", "video_file");
  cfg.video_path = raw.string_or("source.video_path", "");
  cfg.loop = raw.bool_or("source.loop", false);
  cfg.rtsp_url = raw.string_or("source.rtsp.url", "");
  cfg.rtsp_codec = lower(raw.string_or("source.rtsp.codec", "h264"));
  cfg.rtsp_tcp = raw.bool_or("source.rtsp.tcp", true);
  cfg.rtsp_latency_ms = raw.int_or("source.rtsp.latency_ms", 200);
  cfg.life_score_threshold = raw.double_or("detection.life_score_threshold", 0.20);
  cfg.hazard_score_threshold = raw.double_or("detection.hazard_score_threshold", 0.15);
  cfg.nms_iou = raw.double_or("detection.nms_iou", 0.60);
  cfg.max_detections = raw.int_or("detection.max_detections", 100);
  cfg.high_score_threshold = raw.double_or("tracking.high_score_threshold", 0.40);
  cfg.match_iou_threshold = raw.double_or("tracking.match_iou_threshold", 0.20);
  cfg.max_center_distance = raw.double_or("tracking.max_center_distance", 1.5);
  cfg.max_missing_frames = raw.int_or("tracking.max_missing_frames", 15);
  cfg.min_confirmed_hits = raw.int_or("tracking.min_confirmed_hits", 3);
  cfg.near_distance = raw.double_or("danger.near_distance", 0.75);
  cfg.lookahead_s = raw.double_or("danger.lookahead_s", 3.0);
  cfg.output_dir = raw.string_or("output.dir", "output");
  cfg.save_every = raw.int_or("output.save_every", 0);
  cfg.insight_host = raw.string_or("output.insight.host", "");
  cfg.insight_channel = raw.int_or("output.insight.channel", 0);
  cfg.insight_video_port = raw.int_or("output.insight.video_port", 9000);
  cfg.insight_metadata_port = raw.int_or("output.insight.metadata_port", 9100);
  cfg.insight_bitrate_kbps = raw.int_or("output.insight.bitrate_kbps", 4000);
  cfg.frames = raw.int_or("runtime.frames", 0);
  cfg.realtime = raw.bool_or("runtime.realtime", true);
  cfg.profile = raw.bool_or("runtime.profile", false);
  validate_config(cfg);
  return cfg;
}

std::vector<std::string> load_labels(const fs::path& path) {
  require(fs::is_regular_file(path), "labels file does not exist: " + path.string());
  std::ifstream input(path);
  std::vector<std::string> labels;
  for (std::string line; std::getline(input, line);) {
    line = sima_examples::trim_copy(line);
    if (!line.empty())
      labels.push_back(line);
  }
  require(!labels.empty(), "labels file is empty: " + path.string());
  return labels;
}

std::set<int> class_ids(const std::vector<std::string>& labels,
                        const std::vector<std::string>& names, const std::string& setting) {
  std::set<int> ids;
  std::string missing;
  for (const auto& name : names) {
    const auto it = std::find(labels.begin(), labels.end(), name);
    if (it == labels.end()) {
      missing += (missing.empty() ? "" : ", ") + name;
    } else {
      ids.insert(static_cast<int>(it - labels.begin()));
    }
  }
  require(missing.empty(), setting + " names labels the model does not have: " + missing);
  return ids;
}

// YOLO26 with on-device letterbox, normalization, and box decode. Input frames are BGR.
simaai::neat::Model::Options model_options(int num_classes, double score_threshold,
                                           const Config& cfg) {
  simaai::neat::Model::Options opt;
  opt.preprocess.kind = simaai::neat::InputKind::Image;
  opt.preprocess.enable = simaai::neat::AutoFlag::On;
  opt.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::BGR;
  opt.preprocess.resize.enable = simaai::neat::AutoFlag::On;
  opt.preprocess.resize.mode = simaai::neat::ResizeMode::Letterbox;
  opt.preprocess.resize.pad_value = kLetterboxPad;
  opt.preprocess.preset = simaai::neat::NormalizePreset::COCO_YOLO;
  opt.decode_type = simaai::neat::BoxDecodeType::YoloV26;
  opt.num_classes = num_classes;
  opt.score_threshold = static_cast<float>(score_threshold);
  opt.nms_iou_threshold = static_cast<float>(cfg.nms_iou);
  opt.top_k = cfg.max_detections;
  return opt;
}

std::vector<Detection> detect(simaai::neat::Model::Runner& runner, const cv::Mat& frame,
                              int num_classes, int max_detections) {
  const auto outputs = runner.run(std::vector<cv::Mat>{frame});
  require(!outputs.empty(), "a model returned no output");
  std::vector<Detection> boxes;
  for (const auto& b : simaai::neat::decode_bbox_tensor(outputs.front(), frame.cols, frame.rows,
                                                        max_detections, /*strict=*/true)
                           .boxes) {
    if (b.x2 > b.x1 && b.y2 > b.y1 && b.class_id >= 0 && b.class_id < num_classes) {
      boxes.push_back({b.x1, b.y1, b.x2, b.y2, b.score, b.class_id});
    }
  }
  return boxes;
}

struct Frame {
  cv::Mat bgr;
  int64_t pts_ns = -1;
};

// Decodes on its own thread so decoding overlaps inference.
class VideoFileSource {
public:
  VideoFileSource(const std::string& path, bool loop, bool realtime)
      : path_(path), loop_(loop), realtime_(realtime) {
    require(fs::is_regular_file(path), "source video does not exist: " + path);
    cv::VideoCapture probe(path);
    cv::Mat first;
    const bool ok = probe.read(first);
    const double fps = probe.get(cv::CAP_PROP_FPS);
    probe.release();
    require(ok, "failed to read source video: " + path);
    fps_ = std::isfinite(fps) && fps > 0.0 ? fps : 30.0;
    shape_ = first.size();
    type_ = first.type();
    description_ = "video_file=" + path;
    start_ = std::chrono::steady_clock::now();
    decoder_ = std::thread([this] { decode(); });
  }
  ~VideoFileSource() {
    close();
  }

  bool read(Frame& frame) {
    {
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [this] { return !queue_.empty(); });
      frame.bgr = std::move(queue_.front());
      queue_.pop_front();
    }
    changed_.notify_all();
    if (frame.bgr.empty()) {
      std::lock_guard lock(mutex_);
      queue_.push_front(cv::Mat()); // stay at the end
      return false;
    }
    if (realtime_)
      std::this_thread::sleep_until(start_ + std::chrono::duration<double>(index_ / fps_));
    frame.pts_ns = static_cast<int64_t>(std::nearbyint(index_ * 1e9 / fps_));
    ++index_;
    return true;
  }
  double fps() const {
    return fps_;
  }
  const std::string& description() const {
    return description_;
  }
  void close() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    changed_.notify_all();
    if (decoder_.joinable())
      decoder_.join();
  }

private:
  void decode() {
    cv::VideoCapture capture(path_);
    while (true) {
      cv::Mat frame;
      bool ok = capture.read(frame);
      if (!ok && loop_) {
        capture.set(cv::CAP_PROP_POS_FRAMES, 0);
        ok = capture.read(frame);
      }
      if (!ok || frame.size() != shape_ || frame.type() != type_)
        frame = cv::Mat();
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [this] { return stop_ || queue_.size() < kDecodeSlots; });
      if (stop_)
        return;
      const bool end = frame.empty();
      queue_.push_back(std::move(frame));
      lock.unlock();
      changed_.notify_all();
      if (end)
        return;
    }
  }

  std::string path_;
  bool loop_;
  bool realtime_;
  double fps_ = 30.0;
  cv::Size shape_;
  int type_ = 0;
  std::string description_;
  std::chrono::steady_clock::time_point start_;
  int64_t index_ = 0;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<cv::Mat> queue_;
  bool stop_ = false;
  std::thread decoder_;
};

/// Decodes the stream in a Neat graph; the host takes the newest frame each time.
class RtspSource {
public:
  explicit RtspSource(const Config& cfg) : url_(cfg.rtsp_url) {
    sima_examples::RtspStreamInfo probe;
    sima_examples::RtspProbeOptions probe_options;
    probe_options.latency_ms = cfg.rtsp_latency_ms;
    probe_options.rtsp_tcp = cfg.rtsp_tcp;
    (void)sima_examples::probe_rtsp_stream_info(cfg.rtsp_url, probe_options, probe);
    require(probe.width > 0 && probe.height > 0 && probe.fps > 0,
            "failed to probe RTSP frame size and rate: " + cfg.rtsp_url);
    namespace groups = simaai::neat::nodes::groups;
    groups::RtspDecodedInputOptions opt;
    opt.url = cfg.rtsp_url;
    opt.tcp = cfg.rtsp_tcp;
    opt.latency_ms = cfg.rtsp_latency_ms;
    opt.insert_queue = true;
    opt.decoder_raw_output = true;
    opt.out_format = "NV12";
    opt.codec = cfg.rtsp_codec == "h265" ? groups::RtspCodec::H265 : groups::RtspCodec::H264;
    opt.source_fps = probe.fps;
    opt.auto_caps_from_stream = cfg.rtsp_codec == "h264";
    opt.dec_width = probe.width;
    opt.dec_height = probe.height;
    opt.fallback_h264_width = probe.width;
    opt.fallback_h264_height = probe.height;
    opt.output_caps.enable = true;
    opt.output_caps.format = "NV12";
    opt.output_caps.width = probe.width;
    opt.output_caps.height = probe.height;
    opt.output_caps.fps = probe.fps;
    graph_.add(groups::RtspDecodedInput(opt));
    graph_.add(simaai::neat::nodes::Output("frame", simaai::neat::OutputOptions::Latest()));
    simaai::neat::RunOptions run_options;
    run_options.preset = simaai::neat::RunPreset::Realtime;
    run_options.overflow_policy = simaai::neat::OverflowPolicy::KeepLatest;
    run_ = graph_.build(run_options);
    fps_ = probe.fps;
    description_ = "rtsp=" + cfg.rtsp_url + " " + std::to_string(probe.width) + "x" +
                   std::to_string(probe.height) + "@" + std::to_string(probe.fps);
  }
  bool read(Frame& frame) {
    auto sample = run_.pull("frame", kPullTimeoutMs);
    require(sample.has_value(), "timed out waiting for an RTSP frame from " + url_);
    const auto tensors = simaai::neat::tensors_from_sample(*sample, true);
    require(!tensors.empty() && tensors.front().is_nv12(),
            "RTSP source returned a frame that is not NV12");
    const auto& tensor = tensors.front();
    cv::Mat nv12(tensor.height() * 3 / 2, tensor.width(), CV_8U);
    require(tensor.copy_nv12_contiguous_to(nv12.data, nv12.total()),
            "cannot copy the RTSP NV12 frame");
    cv::cvtColor(nv12, frame.bgr, cv::COLOR_YUV2BGR_NV12);
    frame.pts_ns = sample->pts_ns;
    return true;
  }
  double fps() const {
    return fps_;
  }
  const std::string& description() const {
    return description_;
  }
  void close() {
    run_.close();
  }

private:
  std::string url_;
  simaai::neat::Graph graph_{"rtsp_source"};
  simaai::neat::Run run_;
  double fps_ = 0.0;
  std::string description_;
};

struct VideoSender {
  simaai::neat::Graph graph{"insight_video"};
  simaai::neat::Run run;
  int port = 0;
};

/// Encodes the frames the host pushes and sends them to Insight.
VideoSender build_video_sender(const Config& cfg, double fps, int width, int height) {
  const int output_fps = std::max(1, static_cast<int>(std::lround(fps)));
  simaai::neat::InputOptions input_options;
  input_options.payload_type = simaai::neat::PayloadType::Image;
  input_options.format = "BGR";
  input_options.width = width;
  input_options.height = height;
  input_options.depth = 3;
  input_options.fps_n = output_fps;
  input_options.fps_d = 1;
  input_options.do_timestamp = false; // Keep each frame's source timestamp for metadata pairing.
  auto sender_options =
      simaai::neat::nodes::groups::VideoSenderOptions::FromRaw({.fps = output_fps});
  sender_options.host = cfg.insight_host;
  sender_options.channel = cfg.insight_channel;
  sender_options.video_port_base = cfg.insight_video_port;
  sender_options.encoder.bitrate_kbps = cfg.insight_bitrate_kbps;
  VideoSender sender;
  sender.port = sender_options.video_port();
  sender.graph.add(simaai::neat::nodes::Input(input_options));
  sender.graph.add(simaai::neat::nodes::groups::VideoSender(sender_options));
  const cv::Mat seed(height, width, CV_8UC3, cv::Scalar::all(0));
  sender.run = sender.graph.build(simaai::neat::TensorList{simaai::neat::Tensor::from_cv_mat(
      seed, simaai::neat::ImageSpec::PixelFormat::BGR, simaai::neat::TensorMemory::CPU)});
  return sender;
}

void push_frame(simaai::neat::Run& run, const cv::Mat& frame, int64_t pts_ns, int64_t frame_id) {
  auto sample = simaai::neat::make_tensor_sample(
      "", simaai::neat::Tensor::from_cv_mat(frame, simaai::neat::ImageSpec::PixelFormat::BGR,
                                            simaai::neat::TensorMemory::CPU));
  sample.payload_type = simaai::neat::PayloadType::Image;
  sample.media_type = "video/x-raw";
  sample.format = "BGR";
  sample.payload_tag = sample.format;
  sample.pts_ns = pts_ns;
  sample.frame_id = frame_id;
  require(run.push(sample), "Insight video push failed");
}

class Profile {
public:
  explicit Profile(bool enabled) : enabled_(enabled) {
    reset();
  }
  void add(double read, double models, double judge, double publish) {
    if (!enabled_)
      return;
    ++frames_;
    read_ += read;
    models_ += models;
    judge_ += judge;
    publish_ += publish;
    if (frames_ >= 100)
      flush();
  }
  void flush() {
    if (!enabled_ || frames_ == 0)
      return;
    const double elapsed = time_ms() - start_ms_;
    std::printf(
        "[profile] frames=%d fps=%.1f avg_read_ms=%.2f avg_models_ms=%.2f avg_judge_ms=%.2f "
        "avg_publish_ms=%.2f\n",
        frames_, elapsed > 0 ? frames_ * 1000.0 / elapsed : 0.0, read_ / frames_, models_ / frames_,
        judge_ / frames_, publish_ / frames_);
    std::fflush(stdout);
    reset();
  }

private:
  void reset() {
    frames_ = 0;
    start_ms_ = time_ms();
    read_ = models_ = judge_ = publish_ = 0.0;
  }
  bool enabled_;
  int frames_ = 0;
  double start_ms_ = 0.0, read_ = 0.0, models_ = 0.0, judge_ = 0.0, publish_ = 0.0;
};

ObjectTracker new_tracker(const Config& cfg) {
  TrackerConfig tracker_cfg;
  tracker_cfg.high_score_threshold = static_cast<float>(cfg.high_score_threshold);
  tracker_cfg.new_track_threshold = static_cast<float>(cfg.high_score_threshold);
  tracker_cfg.match_iou_threshold = static_cast<float>(cfg.match_iou_threshold);
  tracker_cfg.max_center_distance = static_cast<float>(cfg.max_center_distance);
  tracker_cfg.max_missing_frames = cfg.max_missing_frames;
  tracker_cfg.min_confirmed_hits = cfg.min_confirmed_hits;
  tracker_cfg.center_distance_enabled = true;
  return ObjectTracker(tracker_cfg);
}

template <typename Source> int run_app(const Config& cfg, Source& source) {
  const auto life_labels = load_labels(cfg.life_labels_path);
  const auto life_ids = class_ids(life_labels, cfg.life_classes, "models.life.classes");
  const auto hazard_labels = load_labels(cfg.hazard_labels_path);
  const int fire_id = *class_ids(hazard_labels, {"fire"}, "models.hazard.labels").begin();
  const int life_classes = static_cast<int>(life_labels.size());
  const int hazard_classes = static_cast<int>(hazard_labels.size());
  const fs::path output_dir = cfg.output_dir;
  fs::create_directories(output_dir);
  for (const auto& entry : fs::directory_iterator(output_dir)) {
    const auto name = entry.path().filename().string();
    if (entry.is_regular_file() && entry.path().extension() == ".jpg" &&
        name.rfind("frame_", 0) == 0) {
      fs::remove(entry.path());
    }
  }

  Frame frame;
  require(source.read(frame), "source returned no frames");
  const int width = frame.bgr.cols;
  const int height = frame.bgr.rows;

  // Models: two YOLO26 detectors, each with on-device preprocessing and box decode.
  simaai::neat::Model life_model(cfg.life_model_path,
                                 model_options(life_classes, cfg.life_score_threshold, cfg));
  simaai::neat::Model hazard_model(cfg.hazard_model_path,
                                   model_options(hazard_classes, cfg.hazard_score_threshold, cfg));
  auto life_detector =
      life_model.build(std::vector<cv::Mat>{frame.bgr}, simaai::neat::Model::RouteOptions{});
  auto hazard_detector =
      hazard_model.build(std::vector<cv::Mat>{frame.bgr}, simaai::neat::Model::RouteOptions{});

  auto video = build_video_sender(cfg, source.fps(), width, height);
  simaai::neat::MetadataSenderOptions metadata_options;
  metadata_options.host = cfg.insight_host;
  metadata_options.channel = cfg.insight_channel;
  metadata_options.metadata_port_base = cfg.insight_metadata_port;
  std::string err;
  simaai::neat::MetadataSender metadata_sender(metadata_options, &err);
  require(metadata_sender.ok(), "Insight metadata sender: " + err);
  std::cout << "source: " << source.description() << " frame=" << width << "x" << height << "@"
            << source.fps() << "\n";
  std::cout << "streaming to Insight: " << cfg.insight_host << " video=" << video.port
            << " metadata=" << metadata_sender.metadata_port() << std::endl;

  ObjectTracker tracker = new_tracker(cfg);
  LabelVotes votes;
  SceneCuts cuts;
  DangerJudge judge(source.fps(), height, cfg.near_distance, cfg.lookahead_s);
  Profile profile(cfg.profile);
  double read_ms = 0.0;
  int index = 0, published = 0, in_fire_frames = 0;

  auto publish = [&](Decided& decided) {
    draw_frame(decided.frame, decided.beings);
    push_frame(video.run, decided.frame, decided.pts_ns, decided.index);
    if (!metadata_sender.send_metadata(kMetadataType, frame_metadata(decided.beings),
                                       decided.pts_ns / 1'000'000, std::to_string(decided.index),
                                       &err)) {
      std::cerr << "[WARN] Insight metadata send failed: " << err << "\n";
    }
    in_fire_frames += std::any_of(decided.beings.begin(), decided.beings.end(),
                                  [](const Verdict& b) { return b.in_fire; });
    ++published;
    if (cfg.save_every > 0 && decided.index % cfg.save_every == 0) {
      const fs::path saved = output_dir / cv::format("frame_%06d.jpg", decided.index);
      require(cv::imwrite(saved.string(), decided.frame),
              "failed to write frame: " + saved.string());
    }
  };

  bool more = true;
  while (more) {
    const double models_start = time_ms();
    const auto life_boxes = detect(life_detector, frame.bgr, life_classes, cfg.max_detections);
    const auto hazard_boxes =
        detect(hazard_detector, frame.bgr, hazard_classes, cfg.max_detections);
    const double judge_start = time_ms();
    std::vector<Detection> living, fire_boxes;
    for (const auto& b : life_boxes) {
      if (life_ids.count(b.class_id) && plausible(b, life_labels[b.class_id], width, height))
        living.push_back(b);
    }
    for (const auto& b : hazard_boxes) {
      if (b.class_id == fire_id)
        fire_boxes.push_back(b);
    }
    if (cuts(frame.bgr)) {
      tracker = new_tracker(cfg);
      votes = LabelVotes();
      judge.new_shot();
    }
    const auto merged = merge_overlaps(living, cfg.nms_iou);
    std::vector<Being> tracks;
    for (const auto& t : track_beings(tracker, votes, merged, index)) {
      tracks.push_back({t.track_id, life_labels[t.class_id], {t.x1, t.y1, t.x2, t.y2}});
    }
    std::vector<Box> detections;
    for (const auto& b : merged)
      detections.push_back(box_of(b));
    auto decided =
        judge.add(index, frame.bgr, frame.pts_ns, living, fire_boxes, tracks, detections);
    const double publish_start = time_ms();
    for (auto& item : decided)
      publish(item);
    ++index;
    const double done_ms = time_ms();
    profile.add(read_ms, judge_start - models_start, publish_start - judge_start,
                done_ms - publish_start);
    if (cfg.frames > 0 && index >= cfg.frames)
      break;
    frame = Frame{};
    more = source.read(frame);
    read_ms = time_ms() - done_ms;
  }
  for (auto& item : judge.flush())
    publish(item);
  profile.flush();
  life_detector.close();
  hazard_detector.close();
  video.run.close();
  source.close();
  std::cout << "Done: " << published << " frames, " << in_fire_frames
            << " with a person or animal in fire\n";
  return published > 0 ? 0 : 3;
}

} // namespace

int main(int argc, char** argv) {
  std::cout.setf(std::ios::unitbuf);
  try {
    fs::path config_path = FIRE_RESCUE_DEFAULT_CONFIG; // configs/config.yaml, relative to the working directory
    bool validate_only = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--config" && i + 1 < argc) {
        config_path = argv[++i];
      } else if (arg == "--validate-config-only") {
        validate_only = true;
      } else if (arg == "--help" || arg == "-h") {
        std::cout << "Usage: " << argv[0] << " [--config <path>] [--validate-config-only]\n";
        return 0;
      } else {
        std::cerr << "Error: unknown or incomplete argument: " << arg << "\n";
        return 2;
      }
    }
    if (!fs::is_regular_file(config_path)) {
      std::cerr << "Error: config file not found: " << config_path.string() << "\n";
      return 2;
    }
    const Config cfg = load_config(config_path);
    if (validate_only) {
      std::cout << "Config validated: " << config_path.string() << " (source=" << cfg.source_type
                << ")\n";
      return 0;
    }
    if (cfg.source_type == "video_file") {
      VideoFileSource source(cfg.video_path, cfg.loop, cfg.realtime);
      return run_app(cfg, source);
    }
    RtspSource source(cfg);
    return run_app(cfg, source);
  } catch (const std::exception& e) {
    std::cerr << "[ERR] " << e.what() << "\n";
    return 1;
  }
}
