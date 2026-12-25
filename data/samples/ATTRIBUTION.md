# Sample Traffic Video Attributions

## 1. `data/samples/car-detection.mp4` (Phase 3 Regression Clip)
- **Source Repository:** [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos)
- **Direct Raw URL:** `https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4`
- **License:** Creative Commons Attribution 4.0 International (CC-BY-4.0) — [LICENSE](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE)
- **Stream Metadata (verified):** 768×432, 12.50 FPS, 377 frames (~30.16s), 2,811,553 bytes
- **Geometry Note:** Overhead parking-aisle camera; used for Phase 3 detection/tracking regression testing, **not** representative of a 4-way signalized intersection.

## 2. `data/samples/chiang_mai_intersection.ogv` (Phase 4 Perspective & Phase 13 Offline Signal Clip)
- **Creator / Author:** Amada44 (Wikimedia Commons)
- **Original File:** [File:A intersection with traffic in Chiang Mai, Thailand.ogv](https://commons.wikimedia.org/wiki/File:A_intersection_with_traffic_in_Chiang_Mai,_Thailand.ogv)
- **Direct Original URL:** `https://upload.wikimedia.org/wikipedia/commons/2/21/A_intersection_with_traffic_in_Chiang_Mai%2C_Thailand.ogv`
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (**CC BY-SA 4.0**) — [https://creativecommons.org/licenses/by-sa/4.0/](https://creativecommons.org/licenses/by-sa/4.0/)
- **Stream Metadata (verified):** 1920×1080, 29.97 FPS, 434 frames (~14.48s), 34,524,975 bytes
- **Geometry Note:** Street-level perspective view of a signalized intersection containing cars, motorcycles, pickup trucks, and vans/buses (`configs/lanes_intersection_chiangmai.json`, `bottom_center` anchor). Because it is filmed from one corner at street level rather than a bird's-eye view, the far West approach behind the median has limited visibility compared to the primary incoming North/East approaches and South discharge zone.
- **Modifications in Tracked Derivative Screenshots (`docs/images/sample_chiangmai_e2e_hud.png`):** Video frames were downscaled to `640×360` and annotated with YOLOv8n bounding boxes, ByteTrack tracking IDs, calibrated lane ROI polygons/stop lines (`NORTH_IN`, `EAST_IN`, `SOUTH_OUT`, `WEST_SIDE`), PCU density summaries, and the offline virtual signal status HUD. Under CC BY-SA 4.0, derivative annotated frames and screenshots retain attribution to **Amada44** and are distributed under CC BY-SA 4.0.
