import csv
import glob
import json
import os
import re
from typing import Dict, List, Optional


def detect_encoding_and_read(filepath: str) -> List[Dict[str, str]]:
    """自動偵測 UTF-8 (含 BOM) 或 Big5/CP950 編碼並讀取 CSV"""
    encodings = ["utf-8-sig", "utf-8", "cp950", "big5"]
    for enc in encodings:
        try:
            with open(filepath, mode="r", encoding=enc, newline="") as f:
                # 跳過可能存在的空白列或說明標題列，尋找真正的表頭
                lines = [line for line in f if line.strip()]
                if not lines:
                    return []
                reader = csv.DictReader(lines)
                rows = list(reader)
                # 驗證是否成功解析出常見欄位關鍵字
                if rows and any(
                    any(k in str(col) for k in ["緯度", "經度", "地點", "地址", "縣市"])
                    for col in rows[0].keys()
                ):
                    print(f"[成功讀取] {os.path.basename(filepath)} (編碼: {enc}, 共 {len(rows)} 筆)")
                    return rows
        except Exception:
            continue
    print(f"[讀取失敗] 無法解析檔案編碼或格式: {filepath}")
    return []


def find_col_value(row: Dict[str, str], keywords: List[str]) -> str:
    """模糊比對欄位名稱並取得值"""
    for key, val in row.items():
        if key and any(kw in key.strip() for kw in keywords):
            return (val or "").strip()
    return ""


def parse_float(val: str) -> Optional[float]:
    """安全轉換經緯度浮點數，並驗證台灣本島及離島合理座標範圍"""
    try:
        cleaned = re.sub(r"[^\d.\-]", "", val)
        num = float(cleaned)
        # 台灣經緯度合理範圍：緯度 21.5~26.5，經度 118.0~122.5
        if (21.5 <= num <= 26.5) or (118.0 <= num <= 122.5):
            return round(num, 6)
    except ValueError:
        pass
    return None


def parse_speed_limit(val: str) -> Optional[int]:
    """擷取速限數字（例如 '50公里' -> 50）"""
    match = re.search(r"(\d{2,3})", val)
    if match:
        speed = int(match.group(1))
        if 20 <= speed <= 120:
            return speed
    return None


def normalize_city_name(city: str, address: str) -> str:
    """正規化台灣縣市名稱（統一將 '台' 轉為 '臺'，若無縣市欄則從地址推斷）"""
    tw_cities = [
        "臺北市", "新北市", "桃園市", "臺中市", "臺南市", "高雄市",
        "基隆市", "新竹市", "嘉義市", "新竹縣", "苗栗縣", "彰化縣",
        "南投縣", "雲林縣", "嘉義縣", "屏東縣", "宜蘭縣", "花蓮縣",
        "臺東縣", "澎湖縣", "金門縣", "連江縣"
    ]
    raw_text = f"{city} {address}".replace("台", "臺")
    for c in tw_cities:
        if c in raw_text:
            return c
    if "國道" in raw_text or "高速公路" in raw_text:
        return "國道公路"
    return city.replace("台", "臺") if city else "其他縣市"


def classify_enforcement(raw_type: str, raw_items: str, speed_limit: Optional[int], location: str):
    """智慧判定執法類型與取締項目"""
    combined = f"{raw_type} {raw_items} {location}"
    
    if "區間" in combined:
        e_type = "區間測速"
    elif "違規停車" in combined or "違停" in combined:
        e_type = "違規停車科技執法"
    elif "科技執法" in combined or any(
        kw in combined for kw in ["闖紅燈", "行人", "標線", "雙白線", "轉彎", "未依規定"]
    ):
        e_type = "AI 科技執法"
    else:
        e_type = "固定測速照相"

    # 若原始資料未明確列出取締項目，根據類型與速限自動補全語音播報文案
    if raw_items:
        items = raw_items
    elif e_type == "固定測速照相" and speed_limit:
        items = f"超速行駛（速限 {speed_limit} 公里）"
    elif e_type == "區間測速" and speed_limit:
        items = f"區間平均車速超速（速限 {speed_limit} 公里）"
    else:
        items = "闖紅燈、不禮讓行人、未依標線行駛"

    return e_type, items


def convert_all_csv_to_android_json(input_folder: str = ".", output_filename: str = "tech_enforcement_tw.json"):
    csv_files = glob.glob(os.path.join(input_folder, "*.csv"))
    if not csv_files:
        print("找不到任何 .csv 檔案！請將從 data.gov.tw 下載的 CSV 檔放入相同目錄後再執行。")
        return

    enforcement_list = []
    seen_coords = set()  # 用於去除重複的經緯度點位

    for file in csv_files:
        rows = detect_encoding_and_read(file)
        for row in rows:
            # 1. 解析經緯度（支援常見中文與英文欄位名）
            lat_str = find_col_value(row, ["緯度", "Latitude", "lat", "Y座標"])
            lng_str = find_col_value(row, ["經度", "Longitude", "lng", "lon", "X座標"])
            
            lat = parse_float(lat_str)
            lng = parse_float(lng_str)

            # 防呆：部分政府資料會把經度與緯度欄位寫反，自動交換修正
            if lat and lng and lat > 100 and lng < 30:
                lat, lng = lng, lat

            if not lat or not lng:
                continue  # 略過無有效 GPS 座標的資料

            # 2. 座標去重（小數點後4位約11公尺內視為同一執法點）
            coord_key = (round(lat, 4), round(lng, 4))
            if coord_key in seen_coords:
                continue
            seen_coords.add(coord_key)

            # 3. 擷取地點、縣市、速限與取締項目
            raw_city = find_col_value(row, ["縣市", "市別", "轄區", "City"])
            road = find_col_value(row, ["設置地點", "地點", "路段", "路口", "地址", "Location", "Address"])
            direction = find_col_value(row, ["拍攝方向", "方向", "Direction"])
            speed_str = find_col_value(row, ["速限", "速度限制", "Speed"])
            raw_type = find_col_value(row, ["執法類型", "設備類型", "種類", "Type"])
            raw_items = find_col_value(row, ["取締項目", "違規項目", "偵測項目", "備註", "Items"])

            if not road:
                continue

            city = normalize_city_name(raw_city, road)
            full_location = f"{road}（{direction}）" if direction and direction not in road else road
            speed_limit = parse_speed_limit(speed_str)
            e_type, v_items = classify_enforcement(raw_type, raw_items, speed_limit, full_location)

            point_obj = {
                "id": f"tw_{len(enforcement_list) + 1:04d}",
                "city": city,
                "locationName": full_location,
                "latitude": lat,
                "longitude": lng,
                "enforcementType": e_type,
                "violationItems": v_items,
                "speedLimit": speed_limit
            }
            enforcement_list.append(point_obj)

    # 輸出格式化的 UTF-8 JSON（確保中文不轉義，方便檢視與 App 讀取）
    with open(output_filename, mode="w", encoding="utf-8") as out_f:
        json.dump(enforcement_list, out_f, ensure_ascii=False, indent=2)

    print(f"\n轉換完成！共整理出 {len(enforcement_list)} 筆不重複的有效執法熱點。")
    print(f"已輸出至：{os.path.abspath(output_filename)}")
    print("請將此檔案複製並覆蓋至 Android 專案的 app/src/main/assets/tech_enforcement_tw.json 即可！")


if __name__ == "__main__":
    convert_all_csv_to_android_json()
