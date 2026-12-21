import base64

import cv2
import numpy as np
import streamlit as st

CANVAS_HTML = """
<div class="draw-app">
  <div class="draw-toolbar">
    <div class="draw-group">
      <button type="button" class="draw-btn active" data-tool="fill" title="Gambar garis tertutup, otomatis terisi putih">Isi Otomatis</button>
      <button type="button" class="draw-btn" data-tool="brush" title="Kuas putih bebas">Kuas</button>
      <button type="button" class="draw-btn" data-tool="polygon" title="Klik sudut lalu klik ganda atau tekan Tutup Poligon">Poligon</button>
      <button type="button" class="draw-btn" data-tool="eraser" title="Penghapus hitam">Penghapus</button>
    </div>
    <div class="draw-group">
      <label class="draw-size">Ukuran
        <input type="range" class="size-slider" min="4" max="40" value="18">
        <span class="size-val">18px</span>
      </label>
    </div>
    <div class="draw-group">
      <button type="button" class="draw-btn action" data-action="close-poly" style="display:none;">Tutup Poligon</button>
      <button type="button" class="draw-btn action" data-action="undo">Undo</button>
      <button type="button" class="draw-btn danger" data-action="clear">Bersihkan</button>
    </div>
  </div>
  <div class="draw-stage">
    <canvas class="draw-canvas"></canvas>
    <canvas class="preview-canvas"></canvas>
  </div>
  <div class="draw-hint"></div>
</div>
"""

CANVAS_CSS = """
.draw-app {
  font-family: inherit;
  display: flex;
  flex-direction: column;
  gap: 8px;
  width: 100%;
  box-sizing: border-box;
}
.draw-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 10px;
  border-radius: 8px;
  border: 1px solid rgba(128, 128, 128, 0.35);
  background: rgba(128, 128, 128, 0.08);
}
.draw-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.draw-btn {
  border: 1px solid rgba(128, 128, 128, 0.45);
  background: transparent;
  color: inherit;
  padding: 5px 10px;
  border-radius: 6px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
.draw-btn:hover {
  background: rgba(128, 128, 128, 0.16);
}
.draw-btn.active {
  background: #2563eb;
  border-color: #2563eb;
  color: #ffffff;
}
.draw-btn.danger:hover {
  background: rgba(220, 38, 38, 0.18);
  border-color: #dc2626;
  color: #dc2626;
}
.draw-size {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  opacity: 0.9;
}
.size-slider {
  width: 84px;
  accent-color: #2563eb;
}
.size-val {
  min-width: 34px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.draw-stage {
  position: relative;
  width: 100%;
  max-width: 720px;
  aspect-ratio: 4 / 3;
  border-radius: 8px;
  overflow: hidden;
  border: 2px solid rgba(128, 128, 128, 0.4);
  background: #000000;
  touch-action: none;
}
.draw-canvas,
.preview-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
}
.draw-canvas {
  cursor: crosshair;
}
.preview-canvas {
  pointer-events: none;
}
.draw-hint {
  font-size: 12px;
  opacity: 0.78;
}
"""

CANVAS_JS = """
export default function(component) {
  const { data, parentElement, setStateValue } = component;
  const root = parentElement.querySelector('.draw-app');
  if (!root) return;

  const width = (data && data.width) || 640;
  const height = (data && data.height) || 480;

  if (root.dataset.initialized === '1') {
    if (root._state) {
      root._state.setStateValue = setStateValue;
    }
    return;
  }
  root.dataset.initialized = '1';

  const canvas = root.querySelector('.draw-canvas');
  const preview = root.querySelector('.preview-canvas');
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const pctx = preview.getContext('2d');
  const toolButtons = root.querySelectorAll('.draw-btn[data-tool]');
  const closePolyBtn = root.querySelector('[data-action="close-poly"]');
  const undoBtn = root.querySelector('[data-action="undo"]');
  const clearBtn = root.querySelector('[data-action="clear"]');
  const sizeSlider = root.querySelector('.size-slider');
  const sizeVal = root.querySelector('.size-val');
  const hint = root.querySelector('.draw-hint');

  canvas.width = width;
  canvas.height = height;
  preview.width = width;
  preview.height = height;

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, width, height);

  const hints = {
    fill: 'Mode Isi Otomatis: gambar kontur tertutup dengan mouse/sentuhan, bentuk akan otomatis terisi putih.',
    brush: 'Mode Kuas: gambar bebas garis putih pada latar hitam.',
    polygon: 'Mode Poligon: klik untuk menambah sudut. Klik titik pertama, klik ganda, atau tekan "Tutup Poligon" untuk mengisi bentuk.',
    eraser: 'Mode Penghapus: hapus area putih dengan kuas hitam.',
  };

  const state = {
    tool: 'fill',
    size: Number(sizeSlider.value),
    drawing: false,
    points: [],
    polyPoints: [],
    hoverPoint: null,
    history: [],
    setStateValue,
  };
  root._state = state;

  function saveSnapshot() {
    state.history.push(ctx.getImageData(0, 0, width, height));
    if (state.history.length > 30) {
      state.history.shift();
    }
  }

  function emitImage() {
    if (state.setStateValue) {
      state.setStateValue('image', canvas.toDataURL('image/png'));
    }
  }

  function clearPreview() {
    pctx.clearRect(0, 0, width, height);
  }

  function updateHint() {
    hint.textContent = hints[state.tool] || '';
    closePolyBtn.style.display = state.tool === 'polygon' ? 'inline-block' : 'none';
  }

  function getPos(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left) * (width / rect.width),
      y: (e.clientY - rect.top) * (height / rect.height),
    };
  }

  function drawPolygonPreview() {
    clearPreview();
    if (state.polyPoints.length === 0) return;

    pctx.save();
    pctx.strokeStyle = '#38bdf8';
    pctx.lineWidth = 2;
    pctx.setLineDash([6, 4]);
    pctx.beginPath();
    pctx.moveTo(state.polyPoints[0].x, state.polyPoints[0].y);
    for (let i = 1; i < state.polyPoints.length; i++) {
      pctx.lineTo(state.polyPoints[i].x, state.polyPoints[i].y);
    }
    if (state.hoverPoint) {
      pctx.lineTo(state.hoverPoint.x, state.hoverPoint.y);
    }
    pctx.stroke();

    pctx.setLineDash([]);
    state.polyPoints.forEach((pt, idx) => {
      pctx.beginPath();
      pctx.arc(pt.x, pt.y, idx === 0 ? 7 : 4, 0, Math.PI * 2);
      pctx.fillStyle = idx === 0 ? '#22c55e' : '#38bdf8';
      pctx.fill();
      pctx.strokeStyle = '#ffffff';
      pctx.lineWidth = 1.5;
      pctx.stroke();
    });
    pctx.restore();
  }

  function commitPolygon() {
    if (state.polyPoints.length < 3) return;
    saveSnapshot();
    ctx.save();
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.moveTo(state.polyPoints[0].x, state.polyPoints[0].y);
    for (let i = 1; i < state.polyPoints.length; i++) {
      ctx.lineTo(state.polyPoints[i].x, state.polyPoints[i].y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    state.polyPoints = [];
    state.hoverPoint = null;
    clearPreview();
    emitImage();
  }

  function drawFillPreview() {
    clearPreview();
    if (state.points.length < 2) return;
    pctx.save();
    pctx.strokeStyle = '#38bdf8';
    pctx.lineWidth = 2.5;
    pctx.fillStyle = 'rgba(255, 255, 255, 0.25)';
    pctx.beginPath();
    pctx.moveTo(state.points[0].x, state.points[0].y);
    for (let i = 1; i < state.points.length; i++) {
      pctx.lineTo(state.points[i].x, state.points[i].y);
    }
    pctx.stroke();
    pctx.closePath();
    pctx.fill();
    pctx.restore();
  }

  toolButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.tool = btn.dataset.tool;
      state.drawing = false;
      state.points = [];
      if (state.tool !== 'polygon') {
        state.polyPoints = [];
        state.hoverPoint = null;
      }
      clearPreview();
      toolButtons.forEach((b) => b.classList.toggle('active', b === btn));
      updateHint();
    });
  });

  sizeSlider.addEventListener('input', () => {
    state.size = Number(sizeSlider.value);
    sizeVal.textContent = `${state.size}px`;
  });

  closePolyBtn.addEventListener('click', commitPolygon);

  undoBtn.addEventListener('click', () => {
    if (state.tool === 'polygon' && state.polyPoints.length > 0) {
      state.polyPoints.pop();
      drawPolygonPreview();
      return;
    }
    if (state.history.length > 0) {
      ctx.putImageData(state.history.pop(), 0, 0);
      emitImage();
    }
  });

  clearBtn.addEventListener('click', () => {
    saveSnapshot();
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, width, height);
    state.polyPoints = [];
    state.points = [];
    state.hoverPoint = null;
    clearPreview();
    emitImage();
  });

  canvas.addEventListener('pointerdown', (e) => {
    const pt = getPos(e);

    if (state.tool === 'polygon') {
      if (state.polyPoints.length >= 3) {
        const first = state.polyPoints[0];
        const dist = Math.hypot(pt.x - first.x, pt.y - first.y);
        if (dist <= 16) {
          commitPolygon();
          return;
        }
      }
      state.polyPoints.push(pt);
      drawPolygonPreview();
      return;
    }

    canvas.setPointerCapture(e.pointerId);
    state.drawing = true;
    state.points = [pt];

    if (state.tool === 'brush' || state.tool === 'eraser') {
      saveSnapshot();
      ctx.save();
      ctx.strokeStyle = state.tool === 'brush' ? '#ffffff' : '#000000';
      ctx.fillStyle = ctx.strokeStyle;
      ctx.lineWidth = state.size;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, state.size / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(pt.x, pt.y);
      ctx.restore();
    }
  });

  canvas.addEventListener('pointermove', (e) => {
    const pt = getPos(e);

    if (state.tool === 'polygon') {
      if (state.polyPoints.length > 0) {
        state.hoverPoint = pt;
        drawPolygonPreview();
      }
      return;
    }

    if (!state.drawing) return;

    if (state.tool === 'fill') {
      state.points.push(pt);
      drawFillPreview();
      return;
    }

    const prev = state.points[state.points.length - 1];
    state.points.push(pt);
    ctx.save();
    ctx.strokeStyle = state.tool === 'brush' ? '#ffffff' : '#000000';
    ctx.lineWidth = state.size;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    ctx.restore();
  });

  function finishStroke() {
    if (!state.drawing) return;
    state.drawing = false;

    if (state.tool === 'fill' && state.points.length >= 3) {
      saveSnapshot();
      ctx.save();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.moveTo(state.points[0].x, state.points[0].y);
      for (let i = 1; i < state.points.length; i++) {
        ctx.lineTo(state.points[i].x, state.points[i].y);
      }
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
    state.points = [];
    clearPreview();
    emitImage();
  }

  canvas.addEventListener('pointerup', finishStroke);
  canvas.addEventListener('pointercancel', finishStroke);
  canvas.addEventListener('dblclick', () => {
    if (state.tool === 'polygon') {
      commitPolygon();
    }
  });

  updateHint();
}
"""

_KANVAS_GAMBAR = st.components.v2.component(
    "pcd_tahap1_kanvas_gambar",
    html=CANVAS_HTML,
    css=CANVAS_CSS,
    js=CANVAS_JS,
    isolate_styles=True,
)


def decode_data_url(data_url):
    if not data_url or "," not in data_url:
        return None
    _, encoded = data_url.split(",", 1)
    isi = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    return cv2.imdecode(isi, cv2.IMREAD_COLOR)


def kanvas_gambar_tahap1(width=640, height=480, key="t1_canvas"):
    hasil = _KANVAS_GAMBAR(
        data={"width": width, "height": height},
        key=key,
        on_image_change=lambda: None,
    )
    data_url = getattr(hasil, "image", None)
    return decode_data_url(data_url)
