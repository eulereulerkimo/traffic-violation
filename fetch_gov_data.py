import os
import urllib.request
import json
import ssl

# 忽略部分政府網站舊版 SSL 憑證鏈警告
ssl_context = ssl._create_unverified_context()

# 政府資料開放平臺 (data.gov.tw) 官方資料集 ID 清單
# 7320: 內政部警政署 - 測速執法設置點（涵蓋全台各縣市固定測速與部分科技執法）
DATASET_IDS = [
    "7320",    # 警政署測速執法設置點
    "131355",  # 臺北市科技執法設備設置地點（若ID異動會自動略過）
    "152845",  # 新北市科技執法設備設置地點
]


def fetch_csv_from_datagov(dataset_id: str, save_dir: str = "."):
    api_url = f"https://data.gov.tw{dataset_id}"
    req = urllib.request.Request(
        api_url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    try:
        with urllib.request.urlopen(req, timeout=20, context=ssl_context) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            resources = meta.get("result", {}).get("distribution", [])
            for idx, res in enumerate(resources):
                fmt = str(res.get("resourceFormat", "")).upper()
                dl_url = res.get("resourceDownloadUrl", "")
                if "CSV" in fmt and dl_url:
                    out_file = os.path.join(save_dir, f"gov_{dataset_id}_{idx}.csv")
                    print(f"[下載中] Dataset {dataset_id} -> {dl_url}")
                    dl_req = urllib.request.Request(
                        dl_url,
                        headers={"User-Agent": "Mozilla/5.0"}
                    )
                    with urllib.request.urlopen(dl_req, timeout=30, context=ssl_context) as csv_resp:
                        with open(out_file, "wb") as f:
                            f.write(csv_resp.read())
                    print(f"[下載成功] 已儲存至 {out_file}")
    except Exception as e:
        print(f"[略過] Dataset {dataset_id} 取得失敗: {e}")


if __name__ == "__main__":
    for ds_id in DATASET_IDS:
        fetch_csv_from_datagov(ds_id)
