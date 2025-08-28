import os
import random
import mimetypes
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from PIL import Image
import cv2
import torch
import clip
from flask import Flask, render_template, request, jsonify, send_file
import subprocess
import urllib.parse

app = Flask(__name__)

# Ensure base folders exist
os.makedirs("images", exist_ok=True)
os.makedirs("videos", exist_ok=True)

# --- Load CLIP model ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# --- User Agents ---
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_3) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36",
]

# --- Proxies Loader ---
def load_proxies(file_path="proxies.txt"):
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            return [line.strip() for line in f if line.strip()]
    return []

PROXIES = load_proxies()

# --- Category labels for CLIP ---
CATEGORIES = {
    "Aesthetic Styles": ["minimalist", "pastel", "retro", "vintage", "cottagecore", "indie", "grunge", "dark aesthetic", "dreamy sky"],
    "Nature & Scenery": ["flowers", "beach", "ocean", "mountains", "forest", "trees", "sunset", "sunrise", "galaxy", "space", "stars"],
    "Pop Culture & Fandoms": ["anime", "naruto", "one piece", "demon slayer", "kpop", "bts", "blackpink", "stray kids", "disney", "pixar", "marvel", "dc comics", "studio ghibli"],
    "Art & Abstract": ["abstract art", "geometric shapes", "marble texture", "gradient colors", "collage", "digital art"],
    "Cute & Fun": ["kawaii", "doodles", "donut", "boba tea", "cupcake", "cats", "dogs", "pandas", "frogs", "lion", "tiger", "wolf", "elephant", "giraffe"],
    "Quotes & Text": ["motivational quote", "self-love affirmation", "song lyrics", "minimalist typography"],
    "Seasonal & Festive": ["christmas", "halloween", "valentines day", "summer vibes", "spring flowers"]
}

# Flatten labels for CLIP
ALL_LABELS = []
for main_cat, subcats in CATEGORIES.items():
    for sub in subcats:
        ALL_LABELS.append((main_cat, sub))

# --- CLIP classification ---
def classify_with_clip(image_path):
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)
    texts = clip.tokenize([sub for _, sub in ALL_LABELS]).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(texts)
        similarity = (image_features @ text_features.T).softmax(dim=-1)

    best_idx = similarity.argmax().item()
    main_cat, subcat = ALL_LABELS[best_idx]
    return main_cat, subcat

# --- Downloader ---
def download_with_ytdlp(url):
    try:
        ua = random.choice(USER_AGENTS)
        proxy = random.choice(PROXIES) if PROXIES else None
        filepath = os.path.join("videos", "%(title)s.%(ext)s")

        cmd = [
            "yt-dlp",
            "-f", "bv*[ext=mp4]/bestvideo[ext=mp4]/bv*",
            "-o", filepath,
            "--user-agent", ua,
            "--no-warnings",
            "--restrict-filenames",
            url
        ]
        if proxy:
            cmd.extend(["--proxy", proxy])

        result = subprocess.run(cmd, check=False, capture_output=True, text=True)

        if result.returncode == 0:
            files = sorted(os.listdir("videos"), key=lambda f: os.path.getmtime(os.path.join("videos", f)), reverse=True)
            if files:
                latest = files[0]
                src_path = os.path.join("videos", latest)

                # Extract first frame for classification
                cap = cv2.VideoCapture(src_path)
                success, frame = cap.read()
                cap.release()
                if success:
                    thumb_path = src_path + "_thumb.jpg"
                    cv2.imwrite(thumb_path, frame)
                    cat, subcat = classify_with_clip(thumb_path)
                    os.remove(thumb_path)
                else:
                    cat, subcat = "Uncategorized", "Misc"

                dest_dir = os.path.join("videos", cat, subcat)
                os.makedirs(dest_dir, exist_ok=True)
                new_path = os.path.join(dest_dir, latest)
                os.rename(src_path, new_path)
                return new_path, cat, subcat

        else:
            print("[INFO] yt-dlp failed, trying Pinterest image scrape...")

            headers = {"User-Agent": ua}
            resp = requests.get(url, headers=headers, proxies={"http": proxy, "https": proxy} if proxy else None)

            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                og_image = soup.find("meta", property="og:image")
                if og_image and og_image.get("content"):
                    img_url = og_image["content"]
                    img_resp = requests.get(img_url, headers=headers)
                    if img_resp.status_code == 200:
                        # Get file extension from content type or URL
                        content_type = img_resp.headers.get('Content-Type', '')
                        if 'image/' in content_type:
                            ext = '.' + content_type.split('/')[1]
                        else:
                            # Fallback: get extension from URL
                            ext = os.path.splitext(img_url.split('?')[0])[1]
                            if not ext:
                                ext = '.jpg'
                        
                        safe_name = os.path.basename(img_url).split("?")[0]
                        if not safe_name or '.' not in safe_name:
                            safe_name = f"pinterest_image{ext}"

                        tmp_path = os.path.join("images", f"tmp{ext}")
                        with open(tmp_path, "wb") as f:
                            f.write(img_resp.content)

                        cat, subcat = classify_with_clip(tmp_path)
                        dest_dir = os.path.join("images", cat, subcat)
                        os.makedirs(dest_dir, exist_ok=True)

                        final_path = os.path.join(dest_dir, safe_name)
                        os.rename(tmp_path, final_path)

                        return final_path, cat, subcat

        return None, None, None
    except Exception as e:
        print("Download failed:", e)
        return None, None, None

# --- Metadata extractor ---
def get_file_metadata(filepath):
    try:
        abs_path = os.path.abspath(filepath)
        stats = os.stat(abs_path)
        mimetype, _ = mimetypes.guess_type(abs_path)

        return {
            "Filename": os.path.basename(abs_path),
            "Size (MB)": round(stats.st_size / (1024 * 1024), 2),
            "MIME Type": mimetype or "Unknown",
            "Created": datetime.fromtimestamp(stats.st_ctime).strftime("%Y-%m-%d %H:%M:%S"),
            "Modified": datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "Path": abs_path
        }
    except Exception as e:
        return {"Error": str(e)}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/download", methods=["POST"])
def download():
    url = request.form.get("url")
    if not url:
        return jsonify({"success": False, "error": "No URL provided"})
    
    downloaded_path, category, subcategory = download_with_ytdlp(url)
    if downloaded_path:
        mimetype, _ = mimetypes.guess_type(downloaded_path)
        is_image = mimetype and mimetype.startswith("image")
        metadata = get_file_metadata(downloaded_path)
        
        # Encode the path for URL safety
        encoded_path = urllib.parse.quote(downloaded_path)
        
        return jsonify({
            "success": True,
            "path": encoded_path,
            "is_image": is_image,
            "metadata": metadata,
            "category": category,
            "subcategory": subcategory
        })
    else:
        return jsonify({"success": False, "error": "Download failed"})

@app.route('/download_file')
def download_file():
    path = request.args.get('path')
    if path:
        # Decode the URL-encoded path
        decoded_path = urllib.parse.unquote(path)
        if os.path.exists(decoded_path):
            return send_file(decoded_path, as_attachment=True)
    return "File not found", 404

@app.route('/view_file')
def view_file():
    path = request.args.get('path')
    if path:
        # Decode the URL-encoded path
        decoded_path = urllib.parse.unquote(path)
        if os.path.exists(decoded_path):
            return send_file(decoded_path)
    return "File not found", 404

if __name__ == "__main__":
    app.run(debug=True)