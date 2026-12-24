import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from predict import CLASS_KO, build_model

HTML_PAGE = """<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>태양광 패널 불량 자동 판독기</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "Malgun Gothic", sans-serif;
      background: #0f172a;
      color: #f8fafc;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 32px 16px;
    }
    .container { width: 100%; max-width: 820px; }
    h1 { margin: 0 0 6px; text-align: center; font-size: 1.9rem; }
    .sub { text-align: center; color: #94a3b8; margin-bottom: 24px; }
    .dropzone {
      border: 2px dashed #475569;
      border-radius: 16px;
      padding: 36px 20px;
      text-align: center;
      background: #1e293b;
      cursor: pointer;
      transition: 0.2s;
    }
    .dropzone.dragover { border-color: #38bdf8; background: #1e3a5f; }
    .dropzone input { display: none; }
    .btn {
      display: inline-block;
      margin-top: 12px;
      padding: 10px 20px;
      background: #0284c7;
      color: #fff;
      border-radius: 8px;
      font-weight: 600;
    }
    .result-grid {
      display: none;
      grid-template-columns: 1fr 1.1fr;
      gap: 20px;
      margin-top: 24px;
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 16px;
      padding: 20px;
    }
    @media (max-width: 680px) { .result-grid { grid-template-columns: 1fr; } }
    .preview img {
      width: 100%;
      max-height: 340px;
      object-fit: contain;
      border-radius: 10px;
      background: #0f172a;
    }
    .badge {
      display: inline-block;
      padding: 6px 14px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 0.95rem;
      margin-bottom: 8px;
    }
    .badge.ok { background: #14532d; color: #86efac; }
    .badge.bad { background: #7f1d1d; color: #fca5a5; }
    .pred-title { font-size: 1.35rem; font-weight: 700; margin: 4px 0 16px; }
    .bar-row { margin-bottom: 10px; }
    .bar-label { display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 4px; }
    .bar-bg { background: #0f172a; border-radius: 6px; height: 10px; overflow: hidden; }
    .bar-fill { height: 100%; background: #38bdf8; border-radius: 6px; transition: width 0.35s ease; }
    .bar-fill.top { background: #22c55e; }
    .bar-fill.top.bad { background: #f97316; }
    .status-msg { text-align: center; color: #94a3b8; margin-top: 14px; min-height: 22px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>태양광 패널 불량 자동 판독기</h1>
    <p class="sub">패널 사진을 끌어다 놓거나 선택하면 정상 여부와 5가지 불량/오염 확률을 바로 판독합니다.</p>

    <label class="dropzone" id="dropzone">
      <div>여기에 태양광 패널 이미지를 드래그하거나 클릭해서 선택하세요</div>
      <span class="btn">이미지 선택</span>
      <input type="file" id="fileInput" accept="image/*" />
    </label>
    <div class="status-msg" id="statusMsg"></div>

    <div class="result-grid" id="resultGrid">
      <div class="preview"><img id="previewImg" alt="업로드 이미지" /></div>
      <div>
        <div id="badge" class="badge"></div>
        <div id="predTitle" class="pred-title"></div>
        <div id="bars"></div>
      </div>
    </div>
  </div>

  <script>
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const statusMsg = document.getElementById("statusMsg");
    const resultGrid = document.getElementById("resultGrid");
    const previewImg = document.getElementById("previewImg");
    const badge = document.getElementById("badge");
    const predTitle = document.getElementById("predTitle");
    const bars = document.getElementById("bars");

    async function analyzeFile(file) {
      if (!file) return;
      previewImg.src = URL.createObjectURL(file);
      statusMsg.textContent = "GPU에서 판독 중...";
      try {
        const res = await fetch("/predict", { method: "POST", body: file });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "판독 실패");

        const isClean = data.label === "Clean";
        badge.className = "badge " + (isClean ? "ok" : "bad");
        badge.textContent = isClean ? "정상 패널" : "불량 / 오염 감지";
        predTitle.textContent = `${data.label_ko} (${(data.confidence * 100).toFixed(1)}%)`;

        bars.innerHTML = data.probabilities.map((item, idx) => {
          const pct = (item.prob * 100).toFixed(1);
          const fillCls = idx === 0 ? (isClean ? "bar-fill top" : "bar-fill top bad") : "bar-fill";
          return `
            <div class="bar-row">
              <div class="bar-label"><span>${item.label}</span><span>${pct}%</span></div>
              <div class="bar-bg"><div class="${fillCls}" style="width:${pct}%"></div></div>
            </div>`;
        }).join("");

        resultGrid.style.display = "grid";
        statusMsg.textContent = "";
      } catch (err) {
        statusMsg.textContent = "오류: " + err.message;
      }
    }

    fileInput.addEventListener("change", (e) => analyzeFile(e.target.files[0]));
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      analyzeFile(e.dataTransfer.files[0]);
    });
  </script>
</body>
</html>
"""


def create_handler(model, tf, class_names, device):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                with Image.open(io.BytesIO(raw)) as img:
                    tensor = tf(img.convert("RGB")).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()

                ranked = sorted(
                    [{"label": c, "prob": float(p)} for c, p in zip(class_names, probs)],
                    key=lambda x: x["prob"],
                    reverse=True,
                )
                top = ranked[0]
                payload = {
                    "label": top["label"],
                    "label_ko": CLASS_KO.get(top["label"], top["label"]),
                    "confidence": top["prob"],
                    "probabilities": ranked,
                }
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                body = json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, format, *args):
            return

    return Handler


def main():
    parser = argparse.ArgumentParser(description="태양광 패널 불량 판독 웹 앱")
    parser.add_argument("--checkpoint", type=str, default="outputs/solar_panel/best_model.pt")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    img_size = ckpt["img_size"]

    model = build_model(ckpt["model_name"], len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    server = ThreadingHTTPServer((args.host, args.port), create_handler(model, tf, class_names, device))
    print(f"Solar Panel Classifier Web App running at http://{args.host}:{args.port} (device={device})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
