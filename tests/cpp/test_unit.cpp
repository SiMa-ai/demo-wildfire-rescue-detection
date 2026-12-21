// Unit tests for yolo26-fire-rescue (C++): CLI and configuration rules, the look-alike filter,
// flame masks, scene cuts, the danger rules, drawing, and the Insight message. No model, device, or
// network.
#include "utils/scene_api.cpp"
#include "support/testing/test_checks.h"
#include "support/testing/test_process.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

using sima_examples::testing::expect_contains;
using sima_examples::testing::expect_true;
using sima_examples::testing::spawn_and_wait;
using sima_examples::testing::validate_config_body;
using namespace yolo26_fire_rescue;

namespace {

constexpr const char* kExample = "yolo26-fire-rescue";
const cv::Rect
    kFlame(560, 200, 24,
           24); // 6x6 at 1/4 size: confirmed, but too small to set the whole scene on fire

std::string config_body(const std::vector<std::pair<std::string, std::string>>& replace = {}) {
  std::string body =
      "models:\n"
      "  life:\n"
      "    path: models/life_mpk.tar.gz\n"
      "    labels: models/coco_labels.txt\n"
      "    classes: [person, dog, horse]\n"
      "  hazard:\n"
      "    path: models/hazard_mpk.tar.gz\n"
      "    labels: models/dfire_labels.txt\n"
      "source:\n"
      "  type: video_file\n"
      "  video_path: assets/clip.mp4\n"
      "  loop: false\n"
      "  rtsp:\n"
      "    url: \"\"\n"
      "    codec: h264\n"
      "detection:\n"
      "  life_score_threshold: 0.30\n"
      "  hazard_score_threshold: 0.15\n"
      "tracking:\n"
      "  high_score_threshold: 0.40\n"
      "  min_confirmed_hits: 3\n"
      "danger:\n"
      "  near_distance: 0.75\n"
      "  lookahead_s: 3.0\n"
      "output:\n"
      "  dir: output/unit-test\n"
      "  insight:\n"
      "    host: 127.0.0.1\n"
      "    video_port: 9000\n"
      "    metadata_port: 9100\n"
      "runtime:\n"
      "  frames: 0\n"
      "  realtime: true\n";
  for (const auto& [from, to] : replace) {
    const auto pos = body.find(from);
    if (pos == std::string::npos)
      throw std::runtime_error("test config has no " + from);
    body.replace(pos, from.size(), to);
  }
  return body;
}

Detection det(float x1, float y1, float x2, float y2, float score = 0.8f, int class_id = 0) {
  return {x1, y1, x2, y2, score, class_id};
}

cv::Mat scene(bool flames = true) {
  cv::Mat frame(360, 640, CV_8UC3, cv::Scalar(40, 60, 40));
  if (flames)
    frame(kFlame).setTo(cv::Scalar(0, 128, 255)); // bright orange
  return frame;
}

bool test_help_and_missing_config(const std::string& binary) {
  const auto help = spawn_and_wait(binary, {"--help"}, 20000);
  const auto missing = spawn_and_wait(binary, {"--config", "does-not-exist.yaml"}, 20000);
  return expect_true(help.exit_code == 0, "help exits with code 0") &&
         expect_contains(help.stdout_text, "--validate-config-only", "help lists the flags") &&
         expect_true(missing.exit_code == 2, "missing config exits with code 2") &&
         expect_contains(missing.stderr_text, "config file not found", "missing config is named");
}

bool test_valid_configs_validate(const std::string& binary) {
  const auto video = validate_config_body(
      kExample, binary, "valid_video",
      config_body({{"loop: false", "loop: true"}, {"realtime: true", "realtime: false"}}));
  const auto rtsp =
      validate_config_body(kExample, binary, "valid_rtsp",
                           config_body({{"type: video_file", "type: rtsp"},
                                        {"url: \"\"", "url: rtsp://10.0.0.2:8554/drone"},
                                        {"codec: h264", "codec: H265"}}));
  return expect_true(video.exit_code == 0, "video_file config validates") &&
         expect_contains(video.stdout_text, "source=video_file", "video_file source is reported") &&
         expect_true(rtsp.exit_code == 0, "rtsp config validates") &&
         expect_contains(rtsp.stdout_text, "source=rtsp", "rtsp source is reported");
}

bool test_invalid_configs_are_rejected(const std::string& binary) {
  const std::vector<std::pair<std::pair<std::string, std::string>, std::string>> cases = {
      {{"classes: [person, dog, horse]", "classes: []"}, "models.life.classes"},
      {{"path: models/hazard_mpk.tar.gz", "path: \"\""}, "models.hazard.path"},
      {{"type: video_file", "type: camera"}, "source.type"},
      {{"type: video_file", "type: rtsp"}, "source.rtsp.url"},
      {{"codec: h264", "codec: mjpeg"}, "source.rtsp.codec"},
      {{"loop: false", "loop: sometimes"}, "source.loop"},
      {{"hazard_score_threshold: 0.15", "hazard_score_threshold: 1.5"},
       "detection.hazard_score_threshold"},
      {{"high_score_threshold: 0.40", "high_score_threshold: 0.1"},
       "tracking.high_score_threshold"},
      {{"min_confirmed_hits: 3", "min_confirmed_hits: 0"}, "tracking.min_confirmed_hits"},
      {{"near_distance: 0.75", "near_distance: -1.0"}, "danger.near_distance"},
      {{"lookahead_s: 3.0", "lookahead_s: 0.5"}, "danger.lookahead_s"},
      {{"lookahead_s: 3.0", "lookahead_s: 11"}, "danger.lookahead_s"},
      {{"host: 127.0.0.1", "host: <insight-host-ip>"}, "output.insight.host"},
      {{"metadata_port: 9100", "metadata_port: 9000"}, "must differ"},
      {{"frames: 0", "frames: -1"}, "runtime.frames"},
      {{"realtime: true", "realtime: fast"}, "runtime.realtime"},
  };
  bool ok = true;
  int index = 0;
  for (const auto& [change, message] : cases) {
    const auto result = validate_config_body(kExample, binary, "invalid_" + std::to_string(index++),
                                             config_body({change}));
    ok &= expect_true(result.exit_code == 1, message + " is rejected") &&
          expect_contains(result.stderr_text, message, "rejection names " + message);
  }
  return ok;
}

bool test_hazard_labels_without_fire_fail_clearly(const std::string& binary) {
  const fs::path video = "assets/samples/demo_wildfire_rescue_detection_input.mp4";
  if (!fs::is_regular_file(video)) {
    std::cout << "[SKIP] packaged clip missing, fire label check not run\n";
    return true;
  }
  const fs::path dir = sima_examples::testing::create_test_scratch_dir(kExample, "no_fire_label");
  std::ofstream(dir / "labels.txt") << "smoke\n";
  std::ofstream(dir / "config.yaml")
      << config_body({{"labels: models/dfire_labels.txt",
                       "labels: " + (dir / "labels.txt").string()},
                      {"video_path: assets/clip.mp4", "video_path: " + video.string()},
                      {"dir: output/unit-test", "dir: " + (dir / "out").string()}});
  const auto result = spawn_and_wait(binary, {"--config", (dir / "config.yaml").string()}, 30000);
  fs::remove_all(dir);
  return expect_true(result.exit_code == 1, "hazard labels without fire are rejected") &&
         expect_contains(result.stderr_text,
                         "models.hazard.labels names labels the model does not have: fire",
                         "the missing fire label is named");
}

bool test_class_list_is_read_inline_or_as_a_block() {
  const fs::path dir = fs::temp_directory_path() / "fire_rescue_unit_lists";
  fs::create_directories(dir);
  std::ofstream(dir / "inline.yaml")
      << "models:\n  life:\n    path: a\n    classes: [person, \"dog\" , horse]  # c\n"
         "  hazard:\n    classes: [fire]\n";
  std::ofstream(dir / "block.yaml")
      << "models:\n  hazard:\n    path: b\n  life:\n    classes:\n    - person\n"
         "    - 'dog'\n    path: a\nsource:\n  type: rtsp\n";
  std::ofstream(dir / "none.yaml") << "models:\n  life:\n    path: a\n";
  const std::vector<std::string> expected = {"person", "dog", "horse"};
  const bool ok =
      expect_true(read_yaml_list(dir / "inline.yaml", {"models", "life", "classes"}) == expected,
                  "inline class list is split, unquoted, and stops at a comment") &&
      expect_true(read_yaml_list(dir / "block.yaml", {"models", "life", "classes"}) ==
                      std::vector<std::string>{"person", "dog"},
                  "block class list is read up to the next key") &&
      expect_true(read_yaml_list(dir / "none.yaml", {"models", "life", "classes"}).empty(),
                  "a missing list is empty");
  fs::remove_all(dir);
  return ok;
}

bool test_plausible_rejects_low_score_look_alikes() {
  return expect_true(plausible(det(100, 100, 140, 200, 0.5f), "person", 640, 360),
                     "an upright person is kept") &&
         expect_true(!plausible(det(5, 5, 635, 355, 0.6f), "dog", 640, 360),
                     "a weak frame-filling animal is dropped") &&
         expect_true(plausible(det(5, 5, 635, 355, 0.6f), "person", 640, 360),
                     "a frame-filling person is kept") &&
         expect_true(plausible(det(5, 5, 635, 355, 0.75f), "dog", 640, 360),
                     "a confident frame-filling animal is kept") &&
         expect_true(!plausible(det(100, 100, 300, 180, 0.35f), "person", 640, 360),
                     "a weak wide box is dropped") &&
         expect_true(plausible(det(100, 100, 300, 180, 0.45f), "person", 640, 360),
                     "a confident wide box is kept") &&
         expect_true(plausible(det(0, 100, 200, 180, 0.35f), "person", 640, 360),
                     "a wide box cut by the edge is kept");
}

bool test_flame_mask_and_nearness_on_synthetic_flames() {
  const cv::Mat frame = scene();
  cv::Mat small;
  cv::resize(frame, small, cv::Size(160, 90), 0, 0, cv::INTER_NEAREST);
  const bool masked =
      cv::countNonZero(flame_mask(small)) == 36 && cv::countNonZero(flame_mask(scene(false))) == 0;
  DangerJudge judge(30.0, 360, 0.75, 3.0);
  const Detection fire = det(kFlame.x, kFlame.y, kFlame.br().x, kFlame.br().y, 0.5f, 1);
  const auto seen = judge.flames(frame, {}, {fire});
  const auto empty = judge.flames(frame, {}, {det(10, 10, 100, 100, 0.5f, 1)});
  DangerJudge none(30.0, 360, 0.75, 3.0);
  const auto unconfirmed = none.flames(frame, {}, {});
  const auto covered = none.flames(frame, {det(550, 190, 600, 240)}, {fire});
  return expect_true(masked, "orange pixels are flames, the background is not") &&
         expect_true(seen.confirmed && seen.flames.has_value(),
                     "a fire box over flames is confirmed") &&
         expect_true(!empty.confirmed && empty.flames.has_value(),
                     "a fire box without flames is not, but recent fire keeps the mask") &&
         expect_true(!unconfirmed.flames.has_value(),
                     "no flames are used until a fire box is confirmed") &&
         expect_true(!covered.confirmed, "flames inside a person box are not counted") &&
         expect_true(judge.near_flames({460, 160, 520, 280}, seen.flames),
                     "a being within its near distance is near flames") &&
         expect_true(!judge.near_flames({10, 20, 50, 80}, seen.flames),
                     "a being far away is not") &&
         expect_true(!judge.near_flames({460, 160, 520, 280}, std::nullopt),
                     "nothing is near when there are no flames");
}

bool test_scene_cuts_on_synthetic_frames() {
  SceneCuts cuts;
  const cv::Mat dark = scene(), bright(360, 640, CV_8UC3, cv::Scalar(230, 230, 230));
  cv::Mat moved = dark.clone();
  moved(cv::Rect(100, 100, 20, 20)).setTo(cv::Scalar(0, 128, 255));
  return expect_true(!cuts(dark), "the first frame is not a cut") &&
         expect_true(!cuts(moved), "a small change is not a cut") &&
         expect_true(cuts(bright), "a new picture is a cut") &&
         expect_true(!cuts(bright), "the same picture again is not");
}

struct Track {
  int id;
  Box box;
  int first, last;
};

// Runs the judge over `frames` identical frames (flames until `flames_until`) and returns in_fire
// per frame and id.
std::map<int, std::map<int, bool>> judge_run(const std::vector<Track>& tracks, int frames,
                                             int flames_until) {
  DangerJudge judge(6.0, 360, 0.75, 3.0); // lookahead and recent-fire window: 18 frames
  const cv::Mat with = scene(), without = scene(false);
  const Detection fire = det(kFlame.x, kFlame.y, kFlame.br().x, kFlame.br().y, 0.5f, 1);
  std::map<int, std::map<int, bool>> red;
  auto keep = [&](const std::vector<Decided>& decided) {
    for (const auto& d : decided) {
      for (const auto& v : d.beings)
        red[d.index][v.track_id] = v.in_fire;
    }
  };
  for (int i = 0; i < frames; ++i) {
    const bool lit = i < flames_until;
    std::vector<Being> beings;
    std::vector<Box> boxes;
    std::vector<Detection> living;
    for (const auto& t : tracks) {
      if (i < t.first || i > t.last)
        continue;
      beings.push_back({t.id, "person", t.box});
      boxes.push_back(t.box);
      living.push_back(det(t.box[0], t.box[1], t.box[2], t.box[3]));
    }
    keep(judge.add(i, lit ? with : without, i, living,
                   lit ? std::vector<Detection>{fire} : std::vector<Detection>{}, beings, boxes));
  }
  keep(judge.flush());
  return red;
}

bool test_danger_rules() {
  const Box near{460, 160, 520, 280}, beside{400, 160, 456, 280}, far{10, 20, 50, 80};
  auto red = judge_run({{1, near, 0, 59},
                        {2, beside, 0, 59},
                        {3, far, 0, 59},
                        {4, {200, 20, 240, 80}, 10, 11},
                        {5, {200, 200, 240, 260}, 20, 22}},
                       60, 60);
  bool ok =
      expect_true(red.size() == 60, "every frame is published once") &&
      expect_true(red[30][1] && red[30][2] && !red[30][3],
                  "near flames is red, a being beside a red one is red, a far one is green") &&
      expect_true(!red[10].count(4) && !red[11].count(4),
                  "a being shown on fewer than 3 frames is dropped") &&
      expect_true(red[21].count(5) && !red[21][5], "a being shown on 3 frames is kept");
  // Flames go out at frame 30: the vote turns green at 30, the box stays red for 11 more frames.
  red = judge_run({{1, near, 0, 79}}, 80, 30);
  ok &= expect_true(red[29][1] && red[40][1] && !red[41][1] && !red[79][1],
                    "red is held 11 frames after it ends");
  return ok;
}

bool test_frame_metadata_and_drawing() {
  const std::vector<Verdict> beings = {{1, "person", {100, 100, 120.04, 140.06}, true},
                                       {7, "dog", {200, 50, 260, 90}, false}};
  const std::string message = frame_metadata(beings);
  cv::Mat frame(200, 300, CV_8UC3, cv::Scalar(40, 40, 40));
  draw_frame(frame, beings);
  return expect_true(
             message == "{\"beings\":[{\"id\":1,\"label\":\"person\",\"in_fire\":true,\"bbox\":["
                        "100.0,100.0,20.0,40.1]},"
                        "{\"id\":7,\"label\":\"dog\",\"in_fire\":false,\"bbox\":[200.0,50.0,60.0,"
                        "40.0]}],\"in_fire\":1}",
             "metadata lists beings with in_fire and an x, y, w, h box, then the in-fire count") &&
         expect_true(std::string(kMetadataType) == "fire-rescue",
                     "metadata uses the app's own type") &&
         expect_true(frame.at<cv::Vec3b>(120, 100) == cv::Vec3b(0, 0, 255),
                     "a being in fire gets a red box") &&
         expect_true(frame.at<cv::Vec3b>(70, 260) == cv::Vec3b(20, 255, 57),
                     "a being away from fire gets a green box");
}

bool test_overlapping_boxes_merge_and_labels_follow_votes() {
  const Detection person{10, 10, 60, 160, 0.8f, 0}, horse{12, 12, 62, 158, 0.5f, 17},
      dog{300, 100, 360, 150, 0.6f, 16};
  const auto kept = merge_overlaps({horse, person, dog}, 0.6);
  bool ok = expect_true(kept.size() == 2 && kept[0].class_id == 0 && kept[1].class_id == 16,
                        "overlapping boxes of different classes merge into the best one");
  TrackerConfig config;
  config.high_score_threshold = config.new_track_threshold = 0.4f;
  config.min_confirmed_hits = 1;
  ObjectTracker tracker(config);
  LabelVotes votes;
  const std::vector<std::pair<int, float>> seen = {
      {0, 0.9f}, {0, 0.8f}, {20, 0.6f}, {20, 0.5f}, {0, 0.7f}};
  bool one_person = true;
  for (int frame = 0; frame < static_cast<int>(seen.size()); ++frame) {
    const float f = static_cast<float>(frame);
    const Detection d{100 + f, 50 + f, 150 + f, 200 + f, seen[frame].second, seen[frame].first};
    const auto tracks = track_beings(tracker, votes, {d}, frame);
    one_person &= tracks.size() == 1 && tracks[0].track_id == 1 && tracks[0].class_id == 0;
  }
  ok &= expect_true(one_person, "a person briefly read as an animal stays one person");
  ok &= expect_true(LabelVotes().vote(7, 16, 0.5) == 16, "a new track takes its first class");
  LabelVotes tie;
  tie.vote(1, 16, 0.5);
  ok &= expect_true(tie.vote(1, 3, 0.5) == 3, "a tie goes to the lower class id");
  return ok;
}

} // namespace

bool test_labels_of_side_by_side_beings_do_not_overlap() {
  cv::Mat frame(360, 640, CV_8UC3, cv::Scalar(40, 40, 40));
  std::vector<cv::Rect> placed;
  for (const int x : {100, 145, 190}) draw_tag(frame, "person IN FIRE", x, 100, 220, kRed, placed);
  bool ok = expect_true(placed.size() == 3, "one label per box");
  for (size_t i = 0; i < placed.size(); ++i)
    for (size_t k = i + 1; k < placed.size(); ++k)
      ok &= expect_true((placed[i] & placed[k]).area() == 0, "labels of neighbouring boxes do not overlap");
  return ok;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];
  bool ok = true;
  ok &= test_help_and_missing_config(binary);
  ok &= test_valid_configs_validate(binary);
  ok &= test_invalid_configs_are_rejected(binary);
  ok &= test_hazard_labels_without_fire_fail_clearly(binary);
  ok &= test_class_list_is_read_inline_or_as_a_block();
  ok &= test_plausible_rejects_low_score_look_alikes();
  ok &= test_flame_mask_and_nearness_on_synthetic_flames();
  ok &= test_scene_cuts_on_synthetic_frames();
  ok &= test_danger_rules();
  ok &= test_frame_metadata_and_drawing();
  ok &= test_overlapping_boxes_merge_and_labels_follow_votes();
  ok &= test_labels_of_side_by_side_beings_do_not_overlap();
  return ok ? 0 : 1;
}
