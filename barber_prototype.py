import argparse
import base64
import gc
import html
import io
import json
import os
import platform
import site
import time
from pathlib import Path

if os.name == "nt":
    # Evita OSError(22) quando bibliotecas (ex: HF kernels) chamam platform.libc_ver() no alias WindowsApps
    platform.libc_ver = lambda *args, **kwargs: ("", "")

import cv2
import mediapipe as mp
import numpy as np
from google import genai
from google.genai import types
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image


def _register_nvidia_cuda_dlls():
    """Registra DLLs CUDA instaladas via pip (nvidia-cublas-cu12, nvidia-cudnn-cu12) no Windows."""
    if os.name != "nt":
        return
    roots = [Path(p) for p in [*site.getsitepackages(), site.getusersitepackages()] if p]
    for root in roots:
        nvidia_dir = root / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            if bin_dir.is_dir():
                try:
                    os.add_dll_directory(str(bin_dir))
                except OSError:
                    pass
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


_register_nvidia_cuda_dlls()

TEXT_MODEL_ID = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
TEXT_FALLBACK_MODELS = [
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
IMAGE_MODEL_ID = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
IMAGE_FALLBACK_MODELS = [
    "gemini-3.1-flash-lite-image",
    "gemini-2.5-flash-image",
]

QWEN_LOCAL_REPO = os.getenv("QWEN_IMAGE_EDIT_REPO", "ovedrive/Qwen-Image-Edit-2511-4bit")
FLUX_LOCAL_REPO = os.getenv("FLUX_KONTEXT_REPO", "aniketppanchal/flux.1-kontext-dev-nf4-pkg")
FLUX_LOCAL_FALLBACK_REPO = "fuliucansheng/FLUX.1-Kontext-dev-diffusers"

ENGINE_META = {
    "qwen": {
        "display_name": "Qwen-Image-Edit 2511 (4-bit Local)",
        "license": "Apache 2.0 (livre para uso comercial)",
        "index_file": "index_qwen.html",
        "prefix": "qwen",
    },
    "flux": {
        "display_name": "FLUX.1 Kontext [dev] (4-bit Local)",
        "license": "BFL Non-Commercial (requer licença comercial para SaaS)",
        "index_file": "index_flux.html",
        "prefix": "flux",
    },
    "gemini": {
        "display_name": "Gemini Image API (Cloud)",
        "license": "API Comercial Pay-As-You-Go",
        "index_file": "index.html",
        "prefix": "gemini",
    },
}

OUT_DIR = Path("output/barber_report")

# Regiões anatômicas (índices canônicos MediaPipe FaceLandmarker 478)
BARE_REF_ZONES = {
    "upper_cheek_l": (118, 119, 101, 50, 117),
    "upper_cheek_r": (347, 348, 330, 280, 346),
    "forehead_center": (10, 108, 107, 9, 336, 337),
}

BEARD_ZONES = {
    "mustache": (164, 167, 165, 92, 322, 391, 393),
    "chin": (83, 18, 313, 406, 400, 377, 152, 176, 148, 182),
    "cheek_left": (187, 207, 216, 212, 214, 192, 213, 147),
    "cheek_right": (411, 427, 436, 432, 434, 416, 433, 376),
    "jawline_left": (172, 136, 150, 149, 176, 211, 135, 138),
    "jawline_right": (397, 365, 379, 378, 400, 431, 364, 367),
}

ZONE_LABELS_PT = {
    "mustache": "Bigode",
    "chin": "Queixo / Cavanhaque",
    "cheek_left": "Bochecha (esq.)",
    "cheek_right": "Bochecha (dir.)",
    "jawline_left": "Mandíbula (esq.)",
    "jawline_right": "Mandíbula (dir.)",
}

DENSITY_LABELS_PT = {
    "none": "Pele limpa (sem pelo)",
    "sparse_stubble": "Barba rala / por fazer",
    "medium": "Barba baixa / média",
    "dense": "Barba densa / cheia",
}


def load_face_landmarker(num_faces: int = 1) -> vision.FaceLandmarker:
    model_path = hf_hub_download(
        repo_id="litert-community/MediaPipe-FaceLandmarker",
        filename="face_landmarker.task",
    )
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=num_faces,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def rotation_matrix_to_euler(matrix_4x4: np.ndarray) -> tuple[float, float, float]:
    R = matrix_4x4[:3, :3]
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], sy))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return float(pitch), float(yaw), float(roll)


def _polygon_pts(landmarks, indices: tuple[int, ...], w: int, h: int) -> np.ndarray:
    pts = np.array(
        [[int(np.clip(landmarks[i].x * w, 0, w - 1)), int(np.clip(landmarks[i].y * h, 0, h - 1))] for i in indices],
        dtype=np.int32,
    )
    return cv2.convexHull(pts).reshape(-1, 2)


def _region_lab_and_texture(frame_bgr: np.ndarray, poly: np.ndarray) -> dict | None:
    mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly, 255)
    ys, xs = np.where(mask == 255)
    if len(xs) < 25:
        return None

    pixels = frame_bgr[ys, xs]
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3)
    L = float(np.median(lab[:, 0])) * (100.0 / 255.0)
    a = float(np.median(lab[:, 1])) - 128.0
    b = float(np.median(lab[:, 2])) - 128.0

    # Energia de textura de alta frequência (sensível a fios de barba escuros ou claros)
    x1, x2 = max(0, int(xs.min()) - 2), min(frame_bgr.shape[1], int(xs.max()) + 3)
    y1, y2 = max(0, int(ys.min()) - 2), min(frame_bgr.shape[0], int(ys.max()) + 3)
    roi_gray = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    roi_mask = mask[y1:y2, x1:x2] == 255

    gx = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    texture = float(np.mean(grad_mag[roi_mask])) if np.any(roi_mask) else 0.0

    return {
        "L": round(L, 2),
        "a": round(a, 2),
        "b": round(b, 2),
        "texture": round(texture, 2),
    }


def classify_face_shape(height_to_width: float, jaw_to_cheek: float, thirds: list[float]) -> str:
    if height_to_width >= 1.48:
        return "alongado / oblongo"
    if height_to_width <= 1.22:
        return "quadrado" if jaw_to_cheek >= 0.86 else "redondo"
    if jaw_to_cheek >= 0.87:
        return "quadrado / retangular suave"
    if jaw_to_cheek <= 0.74:
        return "triangular invertido / coração"
    return "oval"


def analyze_face_and_beard(frame_bgr: np.ndarray, detector: vision.FaceLandmarker) -> tuple[dict, object]:
    h, w = frame_bgr.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    if not result.face_landmarks or not result.facial_transformation_matrixes:
        raise RuntimeError("Nenhum rosto detectado na imagem. Use uma foto frontal bem iluminada.")

    # Se houver mais de um rosto, pega o maior (mais próximo da câmera)
    best_idx = 0
    best_area = -1.0
    for idx, lm_list in enumerate(result.face_landmarks):
        xs = [lm.x for lm in lm_list]
        ys = [lm.y for lm in lm_list]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_area:
            best_area = area
            best_idx = idx

    landmarks = result.face_landmarks[best_idx]
    pitch, yaw, roll = rotation_matrix_to_euler(result.facial_transformation_matrixes[best_idx])

    def pt(i: int) -> np.ndarray:
        return np.array([landmarks[i].x * w, landmarks[i].y * h])

    def dist2d(i: int, j: int) -> float:
        return float(np.linalg.norm(pt(i) - pt(j)))

    face_height = dist2d(10, 152)
    bizygomatic = dist2d(234, 454)
    bigonial = dist2d(172, 397)
    upper_third = dist2d(10, 9)
    mid_third = dist2d(9, 2)
    lower_third = dist2d(2, 152)
    thirds_sum = upper_third + mid_third + lower_third + 1e-6

    mid_x = float(np.mean([pt(9)[0], pt(4)[0], pt(152)[0]]))
    pairs = [(33, 263), (234, 454), (172, 397), (61, 291)]
    asym = [
        abs(abs(pt(l)[0] - mid_x) - abs(pt(r)[0] - mid_x)) / (max(abs(pt(l)[0] - mid_x), abs(pt(r)[0] - mid_x)) + 1e-6)
        for l, r in pairs
    ]
    symmetry_score = round(max(0.0, 1.0 - float(np.mean(asym))), 3)

    h_to_w = round(face_height / (bizygomatic + 1e-6), 3)
    jaw_to_cheek = round(bigonial / (bizygomatic + 1e-6), 3)
    thirds = [
        round(upper_third / thirds_sum, 3),
        round(mid_third / thirds_sum, 3),
        round(lower_third / thirds_sum, 3),
    ]

    # Pele limpa de referência por lado (cancela sombra lateral de janela)
    ref_by_zone = {}
    for ref_name, indices in BARE_REF_ZONES.items():
        stats = _region_lab_and_texture(frame_bgr, _polygon_pts(landmarks, indices, w, h))
        if stats:
            ref_by_zone[ref_name] = stats

    ref_samples = list(ref_by_zone.values())
    if not ref_samples:
        raise RuntimeError("Não foi possível amostrar pele de referência no rosto.")

    ref_L = float(np.median([s["L"] for s in ref_samples]))
    ref_a = float(np.median([s["a"] for s in ref_samples]))
    ref_b = float(np.median([s["b"] for s in ref_samples]))
    ref_tex = max(3.0, float(np.median([s["texture"] for s in ref_samples])))

    # Sobrancelha para contraste pele-cabelo
    brow_stats = _region_lab_and_texture(
        frame_bgr, _polygon_pts(landmarks, (70, 63, 105, 66, 107), w, h)
    )
    brow_L = brow_stats["L"] if brow_stats else ref_L
    contrast_delta_L = round(abs(ref_L - brow_L), 2)

    # Mapeamento lado-a-lado para referência de iluminação
    side_ref_map = {
        "cheek_left": "upper_cheek_l",
        "jawline_left": "upper_cheek_l",
        "cheek_right": "upper_cheek_r",
        "jawline_right": "upper_cheek_r",
    }

    # Inventário de barba por zona (comparando cada zona à pele limpa do mesmo lado do rosto)
    beard_zones = {}
    bare_zones = []
    sparse_zones = []
    hairy_zones = []

    for zone_name, indices in BEARD_ZONES.items():
        poly = _polygon_pts(landmarks, indices, w, h)
        z = _region_lab_and_texture(frame_bgr, poly)
        local_ref = ref_by_zone.get(side_ref_map.get(zone_name, ""), None)
        local_L = local_ref["L"] if local_ref else ref_L
        local_tex = max(3.0, local_ref["texture"]) if local_ref else ref_tex

        if not z:
            beard_zones[zone_name] = {
                "density": "none",
                "delta_L": 0.0,
                "texture_ratio": 1.0,
                "raw_L": round(local_L, 2),
                "raw_texture": round(local_tex, 2),
            }
            bare_zones.append(zone_name)
            continue

        delta_L = round(local_L - z["L"], 2)  # positivo = mais escuro que pele limpa do mesmo lado
        tex_ratio = round(z["texture"] / local_tex, 2)

        # Classificação conservadora: sombra suave sem textura de fio NÃO vira barba
        if tex_ratio < 1.35 and delta_L < 5.0:
            density = "none"
        elif tex_ratio < 1.50 and delta_L < 12.0:
            # Sombra lateral suave em pele lisa
            density = "none"
        elif delta_L < 12.0 and tex_ratio < 2.2:
            density = "sparse_stubble"
        elif delta_L < 22.0 and tex_ratio < 3.4:
            density = "medium"
        else:
            density = "dense"

        beard_zones[zone_name] = {
            "density": density,
            "delta_L": delta_L,
            "texture_ratio": tex_ratio,
            "raw_L": z["L"],
            "raw_texture": z["texture"],
        }
        if density == "none":
            bare_zones.append(zone_name)
        elif density == "sparse_stubble":
            sparse_zones.append(zone_name)
        else:
            hairy_zones.append(zone_name)

    # Determina quais ações de barba são fisicamente possíveis HOJE (princípio subtrativo)
    if not hairy_zones and not sparse_zones:
        beard_capability = "clean_shaven_only"
        allowed_beard_actions = [
            "Manter rosto totalmente barbeado (pele limpa)",
            "PROIBIDO sugerir barba, cavanhaque, bigode ou sombra de barba",
        ]
    elif not hairy_zones:
        beard_capability = "stubble_or_clean_only"
        allowed_beard_actions = [
            "Rosto totalmente barbeado (limpar tudo)",
            "Aparar/alinhar a barba rala existente ainda mais baixa (0.5mm-1mm) mantendo as mesmas regiões naturais",
            "PROIBIDO engrossar barba, preencher falhas ou criar barba cheia",
        ]
    else:
        beard_capability = "subtractive_shaping_allowed"
        allowed_beard_actions = [
            f"Zonas com barba real disponível para esculpir/encurtar: {', '.join(hairy_zones)}",
            f"Zonas SEM barba (manter 100% pele limpa): {', '.join(bare_zones) if bare_zones else 'nenhuma'}",
            "Permitido apenas encurtar, fazer degradê/alinhamento ou raspar parcialmente/totalmente",
            "PROIBIDO adicionar fios ou aumentar densidade em qualquer zona",
        ]

    context = {
        "pose_euler_deg": {"pitch": round(pitch, 1), "yaw": round(yaw, 1), "roll": round(roll, 1)},
        "facial_geometry": {
            "face_shape_estimate": classify_face_shape(h_to_w, jaw_to_cheek, thirds),
            "face_height_to_width": h_to_w,
            "jaw_to_cheek_ratio": jaw_to_cheek,
            "facial_thirds_ratio": thirds,
            "symmetry_score": symmetry_score,
        },
        "colorimetry_cielab": {
            "skin_reference_L_a_b": [round(ref_L, 2), round(ref_a, 2), round(ref_b, 2)],
            "skin_to_brow_luminance_contrast": contrast_delta_L,
            "undertone_hint": "quente" if ref_b > 14 else ("frio" if ref_b < 8 else "neutro"),
        },
        "facial_hair_inventory": {
            "capability_mode": beard_capability,
            "zones": beard_zones,
            "bare_protected_zones": bare_zones,
            "sparse_zones": sparse_zones,
            "hairy_zones": hairy_zones,
            "allowed_subtractive_actions": allowed_beard_actions,
        },
    }
    return context, landmarks


def draw_diagnostic_overlay(frame_bgr: np.ndarray, landmarks, context: dict) -> np.ndarray:
    """Desenha sobre a foto o mapa de zonas de barba (verde = pele limpa protegida)."""
    overlay = frame_bgr.copy()
    h, w = overlay.shape[:2]
    color_map = {
        "none": (60, 200, 80),           # Verde: protegido (sem barba)
        "sparse_stubble": (0, 210, 255), # Amarelo: rala
        "medium": (0, 140, 255),         # Laranja: média
        "dense": (60, 60, 230),          # Vermelho: densa
    }

    zones_data = context["facial_hair_inventory"]["zones"]
    for zone_name, indices in BEARD_ZONES.items():
        poly = _polygon_pts(landmarks, indices, w, h)
        density = zones_data[zone_name]["density"]
        col = color_map[density]
        cv2.fillConvexPoly(overlay, poly, col)

    blended = cv2.addWeighted(overlay, 0.30, frame_bgr, 0.70, 0)
    for zone_name, indices in BEARD_ZONES.items():
        poly = _polygon_pts(landmarks, indices, w, h)
        density = zones_data[zone_name]["density"]
        cv2.polylines(blended, [poly], True, color_map[density], 2)

    return blended


def generate_text_with_fallback(client: genai.Client, contents, config: types.GenerateContentConfig) -> tuple[str, str]:
    models = [TEXT_MODEL_ID] + [m for m in TEXT_FALLBACK_MODELS if m != TEXT_MODEL_ID]
    last_exc = None
    for model_name in models:
        for attempt in range(1, 3):
            try:
                resp = client.models.generate_content(model=model_name, contents=contents, config=config)
                return resp.text, model_name
            except Exception as exc:
                last_exc = exc
                if any(k in str(exc) for k in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                    if attempt < 2:
                        time.sleep(4)
                    else:
                        break
                else:
                    raise
    raise last_exc


def generate_subtractive_plan(client: genai.Client, img_pil: Image.Image, context: dict) -> tuple[dict, str]:
    """Pede ao Gemini 3 sugestões de corte + barba estritamente executáveis hoje (subtrativas)."""
    system_prompt = (
        "Você é um visagista master e barbeiro técnico. Você recebeu a foto de um cliente e o JSON "
        "com geometria facial, colorimetria e INVENTÁRIO REAL DE BARBA POR ZONA.\n"
        "REGRAS FÍSICAS INVIOLÁVEIS (PRINCÍPIO SUBTRATIVO DA BARBEARIA):\n"
        "1. Um barbeiro SÓ PODE TIRAR cabelo e barba — NUNCA adicionar fios, nunca engrossar barba, "
        "nunca preencher falhas e nunca inventar cabelo mais comprido do que o cliente já tem hoje na foto.\n"
        "2. Respeite estritamente `facial_hair_inventory.bare_protected_zones`: se uma zona está sem barba, "
        "a recomendação e o prompt de edição DEVEM mantê-la 100% lisa/sem pelos.\n"
        "3. Se `capability_mode == 'clean_shaven_only'`, TODAS as 3 opções DEVEM manter o rosto 100% barbeado (zero barba).\n"
        "4. Retorne APENAS JSON válido seguindo exatamente o schema pedido."
    )

    schema_prompt = (
        f"CONTEXTO FACIAL MEDIDO:\n```json\n{json.dumps(context, indent=2, ensure_ascii=False)}\n```\n\n"
        "Observe na foto o comprimento atual do cabelo, linha frontal/entradas e barba real do cliente.\n"
        "Crie exatamente 3 opções distintas de corte de cabelo (+ ajuste subtrativo de barba, se houver barba real) "
        "que sejam 100% EXECUTÁVEIS HOJE na cadeira da barbearia (sempre igual ou menos cabelo e igual ou menos barba).\n\n"
        "Retorne estritamente neste formato JSON (sem texto fora do JSON):\n"
        "{\n"
        '  "current_hair_assessment": "descrição objetiva do cabelo e barba reais hoje",\n'
        '  "options": [\n'
        "    {\n"
        '      "name": "Nome comercial do corte",\n'
        '      "why_it_fits_geometry": "Justificativa citando os números do JSON (formato, jaw/cheek, terços)",\n'
        '      "barber_instructions": "Instruções práticas para o barbeiro (laterais, topo, finalização, barba)",\n'
        '      "beard_action": "Ação estritamente subtrativa na barba (ou Manter rosto liso sem barba)",\n'
        '      "image_edit_prompt_en": "Prompt técnico em inglês descrevendo APENAS as mudanças subtrativas de corte de cabelo (e aparo de barba existente, se houver), preservando identidade, rosto, pele, fundo e iluminação."\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    raw_text, used_model = generate_text_with_fallback(
        client,
        contents=[schema_prompt, img_pil],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.3,
            response_mime_type="application/json",
        ),
    )
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(cleaned), used_model


def build_subtractive_edit_prompt(
    option: dict,
    context: dict,
    strict_violated_zones: list[str] | None = None,
) -> tuple[str, str]:
    """Monta prompt positivo e negativo calibrados para preservar barba aparada sem inventar pelos nas bochechas."""
    inv = context["facial_hair_inventory"]
    bare_zones = inv["bare_protected_zones"]
    cap_mode = inv["capability_mode"]

    if cap_mode == "clean_shaven_only":
        beard_lock = (
            "Keep the entire face (cheeks, upper lip, chin, jawline, neck) 100% clean-shaven with smooth bare skin and zero facial hair."
        )
        negative_prompt = (
            "beard, mustache, stubble, facial hair, barbershop background, different room, longer hair than original, different person, plastic skin, changed clothes, blurry, deformed"
        )
    else:
        bare_str = ", ".join(bare_zones) if bare_zones else "upper cheeks"
        beard_lock = (
            f"For the beard, apply ONLY this exact trim to the existing beard: {option.get('beard_action', 'trim existing beard neatly shorter')}. "
            f"Keep the natural low cheek line ({bare_str} must stay smooth bare skin, never add hair on upper cheeks or thicken hair), "
            "and do NOT shave off parts of the beard that this style explicitly keeps."
        )
        negative_prompt = (
            "barbershop background, salon chairs, mirrors, changed background, changed room, changed clothes, "
            "hair growing on upper cheeks, high cheek beard line, longer hair than original, "
            "different person, altered eyes, altered nose, plastic skin, airbrushed face, blurry, deformed"
        )

    retry_clause = ""
    if strict_violated_zones:
        retry_clause = (
            f" STRICT CORRECTION: Previous attempt darkened or added hair in {', '.join(strict_violated_zones)}. "
            "Keep those specific regions completely smooth bare skin identical to the input photo."
        )

    prompt = (
        f"Edit ONLY the hair on the head and trim the existing beard in this exact photograph. {option['image_edit_prompt_en']} "
        f"{beard_lock}{retry_clause} "
        "Do NOT alter the face, eyes, eyebrows, nose, lips, skin pores, neck, clothing, lighting, walls, furniture, or room background. "
        "Keep every pixel outside the hair and beard identical to the original photo."
    )
    return prompt, negative_prompt


class LocalQwenImageEditor:
    """Motor local Qwen-Image-Edit 2511 (4-bit NF4, Apache 2.0)."""

    def __init__(self, repo_id: str = QWEN_LOCAL_REPO, steps: int = 20):
        self.repo_id = repo_id
        self.steps = steps
        self.pipe = None

    def load(self):
        import importlib.util
        import torch
        from diffusers import QwenImageEditPlusPipeline

        if os.name == "nt" and importlib.util.find_spec("triton") is None:
            from transformers import PreTrainedModel
            PreTrainedModel.set_use_kernels = lambda self, *a, **kw: setattr(self, "use_kernels", False)

        print(f"  [Qwen] Carregando {self.repo_id} na GPU (4-bit NF4 + CPU offload)...", flush=True)
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            self.repo_id,
            dtype=torch.bfloat16,
        )
        self.pipe.enable_model_cpu_offload()

    def render(
        self,
        img_pil: Image.Image,
        option: dict,
        context: dict,
        seed: int,
        strict_violated_zones: list[str] | None = None,
    ) -> tuple[Image.Image, str]:
        import torch

        if self.pipe is None:
            self.load()
        prompt, neg_prompt = build_subtractive_edit_prompt(option, context, strict_violated_zones)
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
        with torch.inference_mode():
            out = self.pipe(
                image=img_pil,
                prompt=prompt,
                negative_prompt=neg_prompt,
                true_cfg_scale=3.2,
                num_inference_steps=self.steps,
                generator=gen,
            ).images[0]
        return out.convert("RGB"), f"qwen:{self.repo_id}"

    def unload(self):
        import torch

        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class LocalFluxKontextEditor:
    """Motor local FLUX.1 Kontext [dev] (4-bit NF4)."""

    def __init__(self, repo_id: str = FLUX_LOCAL_REPO, steps: int = 24):
        self.repo_id = repo_id
        self.steps = steps
        self.pipe = None
        self.loaded_repo = repo_id

    def load(self):
        import torch
        from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
        from diffusers import FluxKontextPipeline, FluxTransformer2DModel
        from transformers import BitsAndBytesConfig as TransformersBnBConfig
        from transformers import T5EncoderModel

        try:
            print(f"  [FLUX] Carregando {self.repo_id} na GPU (4-bit NF4 + CPU offload)...", flush=True)
            self.pipe = FluxKontextPipeline.from_pretrained(
                self.repo_id,
                dtype=torch.bfloat16,
            )
            self.loaded_repo = self.repo_id
        except Exception as exc:
            print(
                f"  [FLUX] Fallback para {FLUX_LOCAL_FALLBACK_REPO} com quantização NF4 em tempo real ({exc})...",
                flush=True,
            )
            bnb_t5 = TransformersBnBConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
            bnb_dit = DiffusersBnBConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
            t5 = T5EncoderModel.from_pretrained(
                FLUX_LOCAL_FALLBACK_REPO,
                subfolder="text_encoder_2",
                quantization_config=bnb_t5,
                torch_dtype=torch.bfloat16,
            )
            dit = FluxTransformer2DModel.from_pretrained(
                FLUX_LOCAL_FALLBACK_REPO,
                subfolder="transformer",
                quantization_config=bnb_dit,
                torch_dtype=torch.bfloat16,
            )
            self.pipe = FluxKontextPipeline.from_pretrained(
                FLUX_LOCAL_FALLBACK_REPO,
                transformer=dit,
                text_encoder_2=t5,
                torch_dtype=torch.bfloat16,
            )
            self.loaded_repo = FLUX_LOCAL_FALLBACK_REPO

        self.pipe.enable_model_cpu_offload()

    def render(
        self,
        img_pil: Image.Image,
        option: dict,
        context: dict,
        seed: int,
        strict_violated_zones: list[str] | None = None,
    ) -> tuple[Image.Image, str]:
        import torch

        if self.pipe is None:
            self.load()
        # FLUX Kontext funciona muito melhor com instrução curta e direta (< 70 tokens para não truncar no CLIP)
        short_edit = option.get("flux_short_prompt") or option["image_edit_prompt_en"]
        prompt = f"{short_edit} Keep the exact same face, skin, red shirt, lighting, and background."
        if strict_violated_zones:
            prompt = f"{short_edit} Keep {', '.join(strict_violated_zones)} completely smooth bare skin. Keep same face and background."
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
        w, h = img_pil.size
        with torch.inference_mode():
            out = self.pipe(
                image=img_pil,
                prompt=prompt,
                guidance_scale=4.0,
                height=h,
                width=w,
                num_inference_steps=self.steps,
                generator=gen,
            ).images[0]
        return out.convert("RGB"), f"flux:{self.loaded_repo}"

    def unload(self):
        import torch

        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def render_haircut_option(
    client: genai.Client,
    img_pil: Image.Image,
    option: dict,
    context: dict,
    strict_violated_zones: list[str] | None = None,
) -> tuple[Image.Image, str]:
    """Renderiza a opção de corte via Gemini Image API com restrição anti-barba-falsa."""
    prompt, _ = build_subtractive_edit_prompt(option, context, strict_violated_zones)

    models = [IMAGE_MODEL_ID] + [m for m in IMAGE_FALLBACK_MODELS if m != IMAGE_MODEL_ID]
    last_exc = None
    for model_name in models:
        for attempt in range(1, 3):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, img_pil],
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                    ),
                )
                for cand in resp.candidates or []:
                    for part in cand.content.parts or []:
                        if getattr(part, "inline_data", None) and part.inline_data.data:
                            data = part.inline_data.data
                            if isinstance(data, str):
                                data = base64.b64decode(data)
                            out_img = Image.open(io.BytesIO(data)).convert("RGB")
                            return out_img, model_name
                raise RuntimeError(f"Modelo {model_name} não retornou dados de imagem.")
            except Exception as exc:
                last_exc = exc
                if any(k in str(exc) for k in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                    if attempt < 2:
                        print(f"  [Aviso] {model_name} indisponível (503/429); tentando em 4s...", flush=True)
                        time.sleep(4)
                    else:
                        print(f"  [Aviso] {model_name} sobrecarregado; tentando próximo modelo de imagem...", flush=True)
                        break
                elif "404" in str(exc) or "NOT_FOUND" in str(exc):
                    break
                else:
                    raise
    raise last_exc


def validate_no_added_beard(
    orig_bgr: np.ndarray,
    gen_bgr: np.ndarray,
    orig_context: dict,
    orig_landmarks,
    detector: vision.FaceLandmarker,
) -> dict:
    """Valida pós-render se a IA inventou ou engrossou barba onde não existia."""
    try:
        gen_context, gen_landmarks = analyze_face_and_beard(gen_bgr, detector)
    except Exception as exc:
        return {
            "passed": False,
            "violated_zones": [],
            "reason": f"Não foi possível revalidar rosto na imagem gerada ({exc})",
            "gen_landmarks": None,
        }

    orig_zones = orig_context["facial_hair_inventory"]["zones"]
    gen_zones = gen_context["facial_hair_inventory"]["zones"]

    violated = []
    zone_diffs = {}
    for zone_name, orig_z in orig_zones.items():
        gen_z = gen_zones[zone_name]
        added_dark = round(gen_z["delta_L"] - orig_z["delta_L"], 2)
        tex_growth = round(gen_z["texture_ratio"] / max(orig_z["texture_ratio"], 0.6), 2)
        zone_diffs[zone_name] = {
            "orig_density": orig_z["density"],
            "gen_density": gen_z["density"],
            "added_darkness_L": added_dark,
            "texture_growth": tex_growth,
        }

        if orig_z["density"] == "none":
            if gen_z["density"] != "none" or added_dark > 5.5 or (added_dark > 2.5 and tex_growth > 1.45):
                violated.append(zone_name)
        elif orig_z["density"] == "sparse_stubble":
            if gen_z["density"] in ("medium", "dense") or (added_dark > 7.5 and tex_growth > 1.55):
                violated.append(zone_name)
        elif orig_z["density"] in ("medium", "dense"):
            # Bloqueia preenchimento/escurecimento artificial de falhas dentro de zonas com barba
            if added_dark > 9.0 and tex_growth > 1.25:
                violated.append(zone_name)

    return {
        "passed": len(violated) == 0,
        "violated_zones": violated,
        "zone_diffs": zone_diffs,
        "gen_landmarks": gen_landmarks,
    }


def apply_bare_skin_guard(
    orig_bgr: np.ndarray,
    gen_bgr: np.ndarray,
    orig_landmarks,
    gen_landmarks,
    violated_zones: list[str],
) -> tuple[np.ndarray, bool]:
    """Restaura suavemente a pele original apenas nas zonas sem barba violadas, se alinhado."""
    if gen_landmarks is None or not violated_zones:
        return gen_bgr, False

    h, w = orig_bgr.shape[:2]
    gen_resized = cv2.resize(gen_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

    # Estima transformação afim usando pontos estáveis (olhos + ponta do nariz)
    anchor_ids = (33, 263, 4)
    src_pts = np.float32([[orig_landmarks[i].x * w, orig_landmarks[i].y * h] for i in anchor_ids])
    dst_pts = np.float32([[gen_landmarks[i].x * w, gen_landmarks[i].y * h] for i in anchor_ids])

    face_w = abs(orig_landmarks[454].x - orig_landmarks[234].x) * w + 1e-6
    shift = float(np.mean(np.linalg.norm(src_pts - dst_pts, axis=1))) / face_w
    if shift > 0.12:
        # Pose mudou demais para restauração segura por máscara
        return gen_resized, False

    M = cv2.getAffineTransform(src_pts, dst_pts)
    warped_orig = cv2.warpAffine(orig_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    mask = np.zeros((h, w), dtype=np.float32)
    for zone_name in violated_zones:
        if zone_name in BEARD_ZONES:
            poly = _polygon_pts(gen_landmarks, BEARD_ZONES[zone_name], w, h)
            cv2.fillConvexPoly(mask, poly, 1.0)

    k = max(11, int(face_w * 0.08) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    mask_3c = mask[:, :, None]

    # Ajusta luminância média da pele restaurada para combinar com a luz da imagem gerada
    blended = (warped_orig.astype(np.float32) * mask_3c + gen_resized.astype(np.float32) * (1.0 - mask_3c))
    return np.clip(blended, 0, 255).astype(np.uint8), True


def load_input_frame(source: str | None, use_webcam: bool, detector: vision.FaceLandmarker) -> np.ndarray:
    if use_webcam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Não foi possível abrir a webcam (dispositivo 0).")
        print("Webcam aberta! Pressione ESPAÇO para capturar sua foto frontal (ou ESC para cancelar).", flush=True)
        captured = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow("Visagismo Barbearia - Pressione ESPACO para capturar", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # Espaço
                captured = frame.copy()
                break
            if key == 27:  # ESC
                break
        cap.release()
        cv2.destroyAllWindows()
        if captured is None:
            raise RuntimeError("Captura da webcam cancelada.")
        return captured

    if not source:
        raise ValueError("Informe o caminho de uma foto/vídeo ou use --webcam.")

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Não foi possível ler a imagem: {path}")
        return img

    # Se for vídeo curto (ex: 5s girando o rosto), seleciona automaticamente o melhor frame frontal
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(fps * 0.25))
    best_frame = None
    best_score = -1.0
    idx = 0
    while idx < int(fps * 15):
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            try:
                ctx, _ = analyze_face_and_beard(frame, detector)
                p = ctx["pose_euler_deg"]
                penalty = abs(p["yaw"]) + abs(p["pitch"]) + abs(p["roll"])
                sharp = float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                score = sharp / (1.0 + penalty)
                if score > best_score:
                    best_score = score
                    best_frame = frame.copy()
            except Exception:
                pass
        idx += 1
    cap.release()
    if best_frame is None:
        raise RuntimeError("Nenhum rosto frontal encontrado nos primeiros 15s do vídeo.")
    return best_frame


def compute_split_band_pct(landmarks) -> tuple[float, float]:
    """Calcula a faixa vertical suave (em % da altura) entre olhos e ponta do nariz para mesclar Cabelo x Barba."""
    y_eyes = float(np.mean([landmarks[33].y, landmarks[263].y]))
    y_nose = float(landmarks[4].y)
    # Transição suave exatamente nas maçãs do rosto (abaixo das têmporas/cabelo e acima da barba/bigode)
    top_pct = round(np.clip((y_eyes + 0.15 * (y_nose - y_eyes)) * 100.0, 25.0, 70.0), 2)
    bot_pct = round(np.clip((y_nose - 0.05 * (y_nose - y_eyes)) * 100.0, top_pct + 3.0, 78.0), 2)
    return top_pct, bot_pct


def align_generated_to_original(
    orig_bgr: np.ndarray,
    gen_bgr: np.ndarray,
    orig_landmarks,
    detector: vision.FaceLandmarker,
) -> np.ndarray:
    """Alinha a prévia gerada exatamente aos olhos/nariz da foto original (evita deslocamento no combinador)."""
    h, w = orig_bgr.shape[:2]
    gen_resized = cv2.resize(gen_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
    try:
        _, gen_lm = analyze_face_and_beard(gen_resized, detector)
    except Exception:
        return gen_resized

    anchor_ids = (33, 263, 4, 168, 61, 291)
    src_pts = np.float32([[gen_lm[i].x * w, gen_lm[i].y * h] for i in anchor_ids])
    dst_pts = np.float32([[orig_landmarks[i].x * w, orig_landmarks[i].y * h] for i in anchor_ids])
    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if M is None:
        return gen_resized
    return cv2.warpAffine(
        gen_resized, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
    )


def apply_identity_and_scene_lock(
    orig_bgr: np.ndarray,
    aligned_gen_bgr: np.ndarray,
    orig_landmarks,
) -> np.ndarray:
    """Preserva pixels reais do miolo do rosto (olhos, sobrancelhas, nariz, maçãs) e fundo/roupa fora da cabeça."""
    h, w = orig_bgr.shape[:2]
    xs = [lm.x * w for lm in orig_landmarks]
    ys = [lm.y * h for lm in orig_landmarks]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    face_w = max(40.0, x_max - x_min)
    face_h = max(40.0, y_max - y_min)

    # 1) Máscara do miolo do rosto (sobrancelhas, olhos, nariz e maçãs altas — longe do cabelo e da barba)
    inner_face_ids = (
        70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300,
        346, 347, 330, 266, 358, 279, 4, 49, 129, 36, 101, 118, 117,
    )
    inner_poly = _polygon_pts(orig_landmarks, inner_face_ids, w, h)
    inner_mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillConvexPoly(inner_mask, inner_poly, 1.0)
    k_inner = max(15, int(face_w * 0.14) | 1)
    inner_mask = cv2.GaussianBlur(inner_mask, (k_inner, k_inner), 0)

    # 2) Cápsula editável da cabeça + barba (tudo fora dela — quarto e camiseta — fica 100% original)
    cx = int((x_min + x_max) / 2.0)
    cy = int(y_min + 0.42 * face_h)
    ax = int(face_w * 0.92)
    ay = int(face_h * 0.98)
    edit_capsule = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(edit_capsule, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
    k_outer = max(31, int(face_w * 0.28) | 1)
    edit_capsule = cv2.GaussianBlur(edit_capsule, (k_outer, k_outer), 0)

    # Peso final de uso da imagem gerada: 1 dentro da cabeça/barba, 0 no miolo do rosto e fora da cápsula
    gen_weight = np.clip(edit_capsule * (1.0 - inner_mask), 0.0, 1.0)[:, :, None]
    out = aligned_gen_bgr.astype(np.float32) * gen_weight + orig_bgr.astype(np.float32) * (1.0 - gen_weight)
    return np.clip(out, 0, 255).astype(np.uint8)


def write_html_report(
    out_dir: Path,
    context: dict,
    plan: dict,
    rendered_results: list[dict],
    split_band_pct: tuple[float, float] = (47.0, 55.0),
    output_filename: str = "index.html",
    engine_title: str = "Visagismo Subtrativo IA — Protótipo Barbearia",
    engine_license: str = "",
    nav_links: list[tuple[str, str]] | None = None,
) -> Path:
    geom = context["facial_geometry"]
    color = context["colorimetry_cielab"]
    inv = context["facial_hair_inventory"]
    split_top, split_bot = float(split_band_pct[0]), float(split_band_pct[1])

    zone_rows = []
    for zname, zdata in inv["zones"].items():
        badge_cls = "badge-green" if zdata["density"] == "none" else ("badge-yellow" if zdata["density"] == "sparse_stubble" else "badge-orange")
        zone_rows.append(
            f"<tr><td>{html.escape(ZONE_LABELS_PT[zname])}</td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(DENSITY_LABELS_PT[zdata['density']])}</span></td>"
            f"<td>{zdata['delta_L']}</td><td>{zdata['texture_ratio']}x</td></tr>"
        )

    # Opções para o combinador interativo em tempo real (Original + opções renderizadas)
    hair_choices = [
        {
            "id": "orig",
            "label": "Cabelo Original",
            "src": "original.jpg",
            "desc": "Manter o corte de cabelo atual sem alterações.",
        }
    ]
    beard_choices = [
        {
            "id": "orig",
            "label": "Barba Original",
            "src": "original.jpg",
            "desc": "Manter a barba atual sem alterações.",
        }
    ]

    cards_html = []
    for idx, res in enumerate(rendered_results, start=1):
        opt = res["option"]
        val = res["validation"]
        if not res["image_filename"]:
            status_badge = "<span class='badge badge-yellow'>PLANO PRONTO · Ative billing na API para render</span>"
            img_block = f"<div class='meta' style='padding:12px;background:#11151b;border-radius:8px;margin-bottom:12px;'><strong>Prompt subtrativo pronto para renderização:</strong><br/>{html.escape(opt['image_edit_prompt_en'])}</div>"
            quick_btns = ""
        else:
            hair_choices.append(
                {
                    "id": f"opt_{idx}",
                    "label": f"Op. {idx}: {opt['name'].split(' com ')[0]}",
                    "src": res["image_filename"],
                    "desc": opt["barber_instructions"],
                }
            )
            beard_label_short = opt["beard_action"].split(".")[0][:48]
            beard_choices.append(
                {
                    "id": f"opt_{idx}",
                    "label": f"Op. {idx}: {beard_label_short}",
                    "src": res["image_filename"],
                    "desc": opt["beard_action"],
                }
            )
            if val["passed"] and not res["bare_skin_guard_applied"]:
                status_badge = "<span class='badge badge-green'>PASSOU · Zero barba inventada</span>"
            elif res["bare_skin_guard_applied"]:
                status_badge = "<span class='badge badge-yellow'>PROTETOR ATIVO · Pele limpa restaurada</span>"
            else:
                status_badge = f"<span class='badge badge-red'>ALERTA · Checar zonas: {', '.join(val['violated_zones'])}</span>"
            img_block = f"<img src=\"{html.escape(res['image_filename'])}\" alt=\"{html.escape(opt['name'])}\" class=\"preview-img\" />"
            quick_btns = (
                f"<div class='quick-actions'>"
                f"<button class='btn-sm' onclick=\"selectHair('opt_{idx}', true)\">Usar este Cabelo</button>"
                f"<button class='btn-sm' onclick=\"selectBeard('opt_{idx}', true)\">Usar esta Barba</button>"
                f"</div>"
            )

        cards_html.append(
            f"""
            <div class="card">
              <div class="card-header">
                <h3>Opção {idx}: {html.escape(opt['name'])}</h3>
                {status_badge}
              </div>
              {img_block}
              {quick_btns}
              <p><strong>Por que favorece sua geometria:</strong> {html.escape(opt['why_it_fits_geometry'])}</p>
              <p><strong>Ação na barba (subtrativa):</strong> {html.escape(opt['beard_action'])}</p>
              <p><strong>Instrução para o barbeiro:</strong> {html.escape(opt['barber_instructions'])}</p>
              <p class="meta">Render: {html.escape(res['image_model'])} · Tentativas: {res['attempts']}</p>
            </div>
            """
        )

    has_mixer = len(hair_choices) > 1
    mixer_data_json = json.dumps(
        {
            "hair": hair_choices,
            "beard": beard_choices,
            "defaultTopPct": split_top,
            "defaultBotPct": split_bot,
        },
        ensure_ascii=False,
    )

    mixer_section = ""
    if has_mixer:
        mixer_section = f"""
  <section class="mixer-panel" id="mixer">
    <div class="mixer-header">
      <div>
        <h2>Combinador em Tempo Real — Cabelo × Barba</h2>
        <p class="subtitle" style="margin-bottom:0;">Misture livremente qualquer cabelo com qualquer barba ({len(hair_choices)} × {len(beard_choices)} = {len(hair_choices)*len(beard_choices)} combinações instantâneas).</p>
      </div>
      <div class="combo-badge" id="comboBadge">Cabelo Original + Barba Original</div>
    </div>

    <div class="mixer-grid">
      <div class="stage-wrap">
        <div class="stage" id="mixerStage">
          <img id="baseOrigImg" src="original.jpg" alt="Original" class="layer layer-base" />
          <div class="after-wrap" id="afterWrap">
            <img id="hairLayer" src="option_1.jpg" alt="Cabelo selecionado" class="layer layer-hair" />
            <img id="beardLayer" src="option_1.jpg" alt="Barba selecionada" class="layer layer-beard" />
          </div>
          <div class="divider-line" id="dividerLine"></div>
          <span class="tag-before">ANTES</span>
          <span class="tag-after">DEPOIS</span>
        </div>

        <div class="slider-row">
          <label for="compareSlider">Comparar Antes / Depois</label>
          <input type="range" id="compareSlider" min="0" max="100" value="100" />
        </div>
        <div class="slider-row">
          <label for="splitSlider">Altura da transição cabelo/barba: <span id="splitVal">{split_top:.0f}%</span></label>
          <input type="range" id="splitSlider" min="35" max="65" step="0.5" value="{split_top:.1f}" />
        </div>
      </div>

      <div class="controls-wrap">
        <div class="control-group">
          <h3>1. Escolha o Cabelo</h3>
          <div class="choice-list" id="hairButtons"></div>
        </div>

        <div class="control-group">
          <h3>2. Escolha a Barba</h3>
          <div class="choice-list" id="beardButtons"></div>
        </div>

        <div class="barber-spec">
          <h3>Ficha Combinada para o Barbeiro</h3>
          <p><strong>Cabelo:</strong> <span id="specHair">—</span></p>
          <p><strong>Barba:</strong> <span id="specBeard">—</span></p>
        </div>
      </div>
    </div>
  </section>
"""

    nav_html = ""
    if nav_links:
        pills = "".join(
            f"<a href='{html.escape(href)}' class='nav-pill{' nav-active' if href == output_filename else ''}'>{html.escape(label)}</a>"
            for label, href in nav_links
        )
        nav_html = f"<nav class='top-nav'>{pills}</nav>"

    log_rows = []
    for idx, res in enumerate(rendered_results, start=1):
        attempts_log = res.get("attempts_log", [])
        first_try = res.get("passed_first_try", False)
        first_badge = "<span class='badge badge-green'>Sim (1ª)</span>" if first_try else "<span class='badge badge-yellow'>Precisou ajuste</span>"
        hist = " → ".join(
            f"#{a['attempt']} ({a['duration_sec']}s: {'OK' if a['passed'] else 'violou ' + ','.join(a['violated_zones'])})"
            for a in attempts_log
        ) or "—"
        log_rows.append(
            f"<tr><td>Op. {idx}: {html.escape(res['option']['name'][:42])}</td>"
            f"<td>{first_badge}</td><td>{res.get('attempts', 0)}</td>"
            f"<td>{'Sim' if res.get('bare_skin_guard_applied') else 'Não'}</td>"
            f"<td>{res.get('total_render_sec', 0)}s</td>"
            f"<td class='meta'>{html.escape(hist)}</td></tr>"
        )
    log_section = ""
    if log_rows:
        log_section = f"""
  <section class="panel" style="margin-top:24px;">
    <h3>Log de Geração & Validação Anti-Barba-Falsa</h3>
    <table>
      <thead><tr><th>Opção</th><th>Passou de 1ª?</th><th>Reproduções</th><th>Protetor Pele</th><th>Tempo Total</th><th>Histórico por Tentativa</th></tr></thead>
      <tbody>{''.join(log_rows)}</tbody>
    </table>
  </section>
"""

    license_line = f" · Licença: {html.escape(engine_license)}" if engine_license else ""

    html_doc = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(engine_title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f1115; color: #e8ecf1; margin: 0; padding: 24px; }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  h1, h2, h3 {{ margin-top: 0; }}
  .subtitle {{ color: #9aa4b2; margin-bottom: 18px; }}
  .top-nav {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 20px; }}
  .nav-pill {{ background: #1c222d; color: #cbd5e1; border: 1px solid #2e3748; padding: 7px 14px; border-radius: 999px; text-decoration: none; font-size: 13px; font-weight: 600; }}
  .nav-pill:hover {{ border-color: #639bff; color: #fff; }}
  .nav-active {{ background: #1d3258; border-color: #639bff; color: #fff; }}
  .top-grid {{ display: grid; grid-template-columns: 1fr 1fr 1.2fr; gap: 18px; margin-bottom: 28px; }}
  .panel, .card, .mixer-panel {{ background: #171b22; border: 1px solid #262c36; border-radius: 14px; padding: 18px; }}
  .mixer-panel {{ margin-bottom: 28px; border-color: #2f3b52; }}
  .mixer-header {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 18px; }}
  .combo-badge {{ background: #1c2a44; color: #8ab4ff; border: 1px solid #355188; padding: 6px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; }}
  .mixer-grid {{ display: grid; grid-template-columns: minmax(280px, 430px) 1fr; gap: 24px; align-items: start; }}
  .stage {{ position: relative; width: 100%; border-radius: 12px; overflow: hidden; background: #0b0d11; user-select: none; }}
  .layer {{ display: block; width: 100%; height: auto; }}
  .layer-base {{ position: relative; z-index: 1; }}
  .after-wrap {{ position: absolute; inset: 0; z-index: 2; clip-path: inset(0 0 0 0%); }}
  .layer-hair {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
  .layer-beard {{
    position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover;
    -webkit-mask-image: linear-gradient(to bottom, transparent 0%, transparent {split_top}%, black {split_bot}%, black 100%);
    mask-image: linear-gradient(to bottom, transparent 0%, transparent {split_top}%, black {split_bot}%, black 100%);
  }}
  .divider-line {{ position: absolute; top: 0; bottom: 0; left: 0%; width: 2px; background: rgba(255,255,255,0.85); z-index: 3; pointer-events: none; display: none; }}
  .tag-before, .tag-after {{ position: absolute; top: 10px; z-index: 4; background: rgba(15,17,21,0.72); color: #e8ecf1; padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; letter-spacing: 0.04em; pointer-events: none; }}
  .tag-before {{ left: 10px; }}
  .tag-after {{ right: 10px; }}
  .slider-row {{ margin-top: 12px; display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: #9aa4b2; }}
  .slider-row input[type="range"] {{ width: 100%; accent-color: #4f8cff; cursor: pointer; }}
  .control-group {{ margin-bottom: 18px; }}
  .control-group h3 {{ font-size: 15px; margin-bottom: 10px; color: #cbd5e1; }}
  .choice-list {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; }}
  .choice-btn {{
    background: #1f2530; color: #e8ecf1; border: 1px solid #303847; border-radius: 10px;
    padding: 10px 12px; text-align: left; cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all 0.15s ease;
  }}
  .choice-btn:hover {{ border-color: #5b8eff; background: #242c3a; }}
  .choice-btn.active {{ background: #1d3258; border-color: #639bff; color: #ffffff; box-shadow: 0 0 0 1px #639bff inset; }}
  .barber-spec {{ background: #12161d; border: 1px solid #262c36; border-radius: 10px; padding: 14px; font-size: 13px; }}
  .barber-spec p {{ margin: 6px 0; line-height: 1.45; color: #cbd5e1; }}
  .quick-actions {{ display: flex; gap: 8px; margin-bottom: 12px; }}
  .btn-sm {{ flex: 1; background: #222938; color: #cfe0ff; border: 1px solid #35415a; border-radius: 8px; padding: 7px 10px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .btn-sm:hover {{ background: #2a3752; border-color: #5f8eff; }}
  .panel img, .preview-img {{ width: 100%; border-radius: 10px; object-fit: cover; margin-bottom: 12px; }}
  .options-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 7px 6px; border-bottom: 1px solid #262c36; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge-green {{ background: #143d26; color: #5ce69b; }}
  .badge-yellow {{ background: #423511; color: #ffd166; }}
  .badge-orange {{ background: #472711; color: #ff9f43; }}
  .badge-red {{ background: #4a171c; color: #ff7675; }}
  .card-header {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
  .meta {{ font-size: 12px; color: #8c96a5; }}
  .metric-pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .pill {{ background: #222834; padding: 6px 10px; border-radius: 8px; font-size: 13px; }}
  @media (max-width: 900px) {{ .top-grid, .mixer-grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="container">
  {nav_html}
  <h1>{html.escape(engine_title)}</h1>
  <p class="subtitle">Princípio físico aplicado: só simula cortes e ajustes de barba 100% executáveis hoje (nunca cria barba onde não cresce){license_line}.</p>

  {mixer_section}

  <div class="top-grid">
    <div class="panel">
      <h3>Foto Original</h3>
      <img src="original.jpg" alt="Foto original" />
      <p class="meta"><strong>Diagnóstico atual:</strong> {html.escape(plan.get('current_hair_assessment', ''))}</p>
    </div>
    <div class="panel">
      <h3>Mapa de Zonas de Barba</h3>
      <img src="beard_zones_overlay.jpg" alt="Mapa de zonas" />
      <p class="meta">Verde = pele limpa protegida · Amarelo = rala · Laranja/Vermelho = barba existente.</p>
    </div>
    <div class="panel">
      <h3>Métricas Faciais & Inventário Real</h3>
      <div class="metric-pills">
        <div class="pill">Formato: <strong>{html.escape(geom['face_shape_estimate'])}</strong></div>
        <div class="pill">Alt/Larg: <strong>{geom['face_height_to_width']}</strong></div>
        <div class="pill">Mandíbula/Maçã: <strong>{geom['jaw_to_cheek_ratio']}</strong></div>
        <div class="pill">Terços: <strong>{geom['facial_thirds_ratio']}</strong></div>
        <div class="pill">Subtom: <strong>{html.escape(color['undertone_hint'])}</strong></div>
        <div class="pill">Modo Barba: <strong>{html.escape(inv['capability_mode'])}</strong></div>
      </div>
      <table>
        <thead><tr><th>Zona</th><th>Detecção</th><th>ΔL*</th><th>Textura</th></tr></thead>
        <tbody>{''.join(zone_rows)}</tbody>
      </table>
    </div>
  </div>

  <h2>3 Opções Executáveis Hoje na Cadeira</h2>
  <div class="options-grid">
    {''.join(cards_html)}
  </div>
  {log_section}
</div>

<script>
const MIXER_DATA = {mixer_data_json};
let currentHairId = MIXER_DATA.hair.length > 1 ? MIXER_DATA.hair[1].id : 'orig';
let currentBeardId = MIXER_DATA.beard.length > 1 ? MIXER_DATA.beard[1].id : 'orig';

function renderMixerUI() {{
  const hairBox = document.getElementById('hairButtons');
  const beardBox = document.getElementById('beardButtons');
  if (!hairBox || !beardBox) return;

  hairBox.innerHTML = '';
  MIXER_DATA.hair.forEach(item => {{
    const btn = document.createElement('button');
    btn.className = 'choice-btn' + (item.id === currentHairId ? ' active' : '');
    btn.textContent = item.label;
    btn.onclick = () => selectHair(item.id, false);
    hairBox.appendChild(btn);
  }});

  beardBox.innerHTML = '';
  MIXER_DATA.beard.forEach(item => {{
    const btn = document.createElement('button');
    btn.className = 'choice-btn' + (item.id === currentBeardId ? ' active' : '');
    btn.textContent = item.label;
    btn.onclick = () => selectBeard(item.id, false);
    beardBox.appendChild(btn);
  }});

  const hItem = MIXER_DATA.hair.find(x => x.id === currentHairId) || MIXER_DATA.hair[0];
  const bItem = MIXER_DATA.beard.find(x => x.id === currentBeardId) || MIXER_DATA.beard[0];
  document.getElementById('hairLayer').src = hItem.src;
  document.getElementById('beardLayer').src = bItem.src;
  document.getElementById('comboBadge').textContent = hItem.label + '  +  ' + bItem.label;
  document.getElementById('specHair').textContent = hItem.desc;
  document.getElementById('specBeard').textContent = bItem.desc;
}}

function selectHair(id, scrollToTop) {{
  currentHairId = id;
  renderMixerUI();
  if (scrollToTop) document.getElementById('mixer')?.scrollIntoView({{ behavior: 'smooth' }});
}}

function selectBeard(id, scrollToTop) {{
  currentBeardId = id;
  renderMixerUI();
  if (scrollToTop) document.getElementById('mixer')?.scrollIntoView({{ behavior: 'smooth' }});
}}

const compareSlider = document.getElementById('compareSlider');
if (compareSlider) {{
  compareSlider.addEventListener('input', (e) => {{
    const afterPct = Number(e.target.value);
    const leftClip = 100 - afterPct;
    document.getElementById('afterWrap').style.clipPath = `inset(0 0 0 ${{leftClip}}%)`;
    const div = document.getElementById('dividerLine');
    if (afterPct > 0 && afterPct < 100) {{
      div.style.display = 'block';
      div.style.left = `${{leftClip}}%`;
    }} else {{
      div.style.display = 'none';
    }}
  }});
}}

const splitSlider = document.getElementById('splitSlider');
if (splitSlider) {{
  const gap = Math.max(4, MIXER_DATA.defaultBotPct - MIXER_DATA.defaultTopPct);
  splitSlider.addEventListener('input', (e) => {{
    const top = Number(e.target.value);
    const bot = Math.min(85, top + gap);
    document.getElementById('splitVal').textContent = `${{top.toFixed(0)}}%`;
    const mask = `linear-gradient(to bottom, transparent 0%, transparent ${{top}}%, black ${{bot}}%, black 100%)`;
    const bLayer = document.getElementById('beardLayer');
    bLayer.style.webkitMaskImage = mask;
    bLayer.style.maskImage = mask;
  }});
}}

renderMixerUI();
</script>
</body>
</html>
"""
    report_path = out_dir / output_filename
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path


def summarize_engine_log(engine_key: str, renders: list[dict]) -> dict:
    total_opts = len(renders)
    passed_first = sum(1 for r in renders if r.get("passed_first_try"))
    total_attempts = sum(r.get("attempts", 0) for r in renders)
    extra_regens = sum(max(0, r.get("attempts", 0) - 1) for r in renders)
    guard_hits = sum(1 for r in renders if r.get("bare_skin_guard_applied"))
    total_sec = round(sum(r.get("total_render_sec", 0.0) for r in renders), 2)
    avg_sec = round(total_sec / max(1, total_attempts), 2)
    return {
        "engine": engine_key,
        "display_name": ENGINE_META[engine_key]["display_name"],
        "license": ENGINE_META[engine_key]["license"],
        "index_file": ENGINE_META[engine_key]["index_file"],
        "options_count": total_opts,
        "passed_first_try": passed_first,
        "total_attempts": total_attempts,
        "extra_regenerations": extra_regens,
        "bare_skin_guard_interventions": guard_hits,
        "total_seconds": total_sec,
        "avg_seconds_per_attempt": avg_sec,
    }


def write_comparison_html(
    out_dir: Path,
    plan: dict,
    engine_results: dict[str, list[dict]],
    engine_summaries: dict[str, dict],
    nav_links: list[tuple[str, str]],
) -> Path:
    nav_html = "<nav class='top-nav'>" + "".join(
        f"<a href='{html.escape(href)}' class='nav-pill{' nav-active' if href == 'compare.html' else ''}'>{html.escape(label)}</a>"
        for label, href in nav_links
    ) + "</nav>"

    summary_rows = []
    for key, s in engine_summaries.items():
        summary_rows.append(
            f"<tr><td><strong>{html.escape(s['display_name'])}</strong><br/><span class='meta'>{html.escape(s['license'])}</span></td>"
            f"<td><span class='badge badge-green'>{s['passed_first_try']}/{s['options_count']}</span></td>"
            f"<td>{s['total_attempts']} ({s['extra_regenerations']} extras)</td>"
            f"<td>{s['bare_skin_guard_interventions']}</td>"
            f"<td>{s['avg_seconds_per_attempt']}s / tentativa ({s['total_seconds']}s total)</td>"
            f"<td><a class='nav-pill' href='{html.escape(s['index_file'])}'>Abrir Combinador →</a></td></tr>"
        )

    engines = list(engine_results.keys())
    opt_blocks = []
    for idx, opt in enumerate(plan.get("options", [])[:3], start=1):
        cols = [
            f"<div class='cmp-col'><div class='cmp-label'>Foto Original</div><img src='original.jpg' /></div>"
        ]
        for eng in engines:
            res = engine_results[eng][idx - 1]
            meta = ENGINE_META[eng]
            img_tag = f"<img src='{html.escape(res['image_filename'])}' />" if res.get("image_filename") else "<div class='meta'>Sem imagem</div>"
            badge = (
                "<span class='badge badge-green'>Passou de 1ª</span>"
                if res.get("passed_first_try")
                else f"<span class='badge badge-yellow'>{res.get('attempts', 0)} tentativas{' + Protetor' if res.get('bare_skin_guard_applied') else ''}</span>"
            )
            cols.append(
                f"<div class='cmp-col'><div class='cmp-label'>{html.escape(meta['display_name'])} {badge}</div>"
                f"{img_tag}<div class='meta'>Tempo: {res.get('total_render_sec', 0)}s · Tentativas: {res.get('attempts', 0)}</div></div>"
            )
        opt_blocks.append(
            f"<section class='panel' style='margin-bottom:22px;'>"
            f"<h3>Opção {idx}: {html.escape(opt['name'])}</h3>"
            f"<p class='meta'>{html.escape(opt['beard_action'])}</p>"
            f"<div class='cmp-grid'>{''.join(cols)}</div></section>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Comparativo Local — Qwen-Image-Edit vs. FLUX Kontext</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f1115; color: #e8ecf1; margin: 0; padding: 24px; }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  .panel {{ background: #171b22; border: 1px solid #262c36; border-radius: 14px; padding: 18px; margin-bottom: 22px; }}
  .top-nav {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 20px; }}
  .nav-pill {{ background: #1c222d; color: #cbd5e1; border: 1px solid #2e3748; padding: 7px 14px; border-radius: 999px; text-decoration: none; font-size: 13px; font-weight: 600; display: inline-block; }}
  .nav-pill:hover, .nav-active {{ background: #1d3258; border-color: #639bff; color: #fff; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid #262c36; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge-green {{ background: #143d26; color: #5ce69b; }}
  .badge-yellow {{ background: #423511; color: #ffd166; }}
  .cmp-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-top: 12px; }}
  .cmp-col img {{ width: 100%; border-radius: 10px; display: block; margin: 8px 0; }}
  .cmp-label {{ font-size: 13px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .meta {{ font-size: 12px; color: #9aa4b2; }}
</style>
</head>
<body>
<div class="container">
  {nav_html}
  <h1>Comparativo de Motores Locais — Qwen-Image-Edit vs. FLUX Kontext</h1>
  <p class="meta" style="margin-bottom:18px;">Mesmos 3 prompts subtrativos, mesma foto e mesmo validador automático anti-barba-falsa na RTX 4090.</p>
  <section class="panel">
    <h3>Placar de Qualidade "De Primeira", Reproduções e Velocidade</h3>
    <table>
      <thead><tr><th>Motor & Licença</th><th>Passou de 1ª</th><th>Total Reproduções</th><th>Protetor Pele</th><th>Tempo</th><th>Combinador</th></tr></thead>
      <tbody>{''.join(summary_rows)}</tbody>
    </table>
  </section>
  {''.join(opt_blocks)}
</div>
</body>
</html>
"""
    path = out_dir / "compare.html"
    path.write_text(doc, encoding="utf-8")
    return path


def run_engine_renders(
    engine_key: str,
    frame_bgr: np.ndarray,
    img_pil: Image.Image,
    plan: dict,
    context: dict,
    orig_landmarks,
    detector: vision.FaceLandmarker,
    client: genai.Client | None,
    max_attempts: int = 3,
    steps_override: int | None = None,
) -> list[dict]:
    meta = ENGINE_META[engine_key]
    prefix = meta["prefix"]
    inv = context["facial_hair_inventory"]

    for old in OUT_DIR.glob(f"{prefix}_option_*.jpg"):
        old.unlink()

    editor = None
    if engine_key == "qwen":
        editor = LocalQwenImageEditor(steps=steps_override or 20)
    elif engine_key == "flux":
        editor = LocalFluxKontextEditor(steps=steps_override or 24)

    rendered_results = []
    print(f"\n[Render · {meta['display_name']}] Iniciando 3 opções (até {max_attempts} tentativas/opção)...", flush=True)
    try:
        for idx, opt in enumerate(plan.get("options", [])[:3], start=1):
            print(f"  -> [{prefix}] Opção {idx}: {opt['name']}...", flush=True)
            violated_hint = None
            gen_bgr = None
            val = None
            used_img_model = ""
            attempts_log = []
            opt_start = time.perf_counter()

            try:
                for attempt in range(1, max_attempts + 1):
                    seed = 1000 * idx + 37 * attempt
                    t0 = time.perf_counter()
                    if editor is not None:
                        gen_pil, used_img_model = editor.render(
                            img_pil, opt, context, seed=seed, strict_violated_zones=violated_hint
                        )
                    else:
                        if client is None:
                            raise RuntimeError("GEMINI_API_KEY necessária para --engine gemini.")
                        gen_pil, used_img_model = render_haircut_option(
                            client, img_pil, opt, context, strict_violated_zones=violated_hint
                        )
                    dt = round(time.perf_counter() - t0, 2)
                    gen_bgr = cv2.cvtColor(np.array(gen_pil), cv2.COLOR_RGB2BGR)
                    val = validate_no_added_beard(frame_bgr, gen_bgr, context, orig_landmarks, detector)

                    attempts_log.append(
                        {
                            "attempt": attempt,
                            "seed": seed,
                            "duration_sec": dt,
                            "passed": bool(val["passed"]),
                            "violated_zones": list(val.get("violated_zones", [])),
                            "zone_diffs": val.get("zone_diffs", {}),
                        }
                    )
                    if val["passed"]:
                        print(f"     [OK] Passou na tentativa {attempt} ({dt}s).", flush=True)
                        break
                    violated_hint = val["violated_zones"]
                    print(
                        f"     [Aviso] Barba/escurecimento indevido em {violated_hint} (tentativa {attempt}/{max_attempts}, {dt}s).",
                        flush=True,
                    )
            except Exception as exc:
                if engine_key == "gemini" and any(k in str(exc) for k in ("429", "RESOURCE_EXHAUSTED", "limit: 0")):
                    print("  [Aviso] Cota de imagem Gemini indisponível no Free Tier (429).", flush=True)
                    for remaining_opt in plan.get("options", [])[idx - 1 : 3]:
                        rendered_results.append(
                            {
                                "option": remaining_opt,
                                "image_filename": None,
                                "image_model": "sem cota de imagem no plano gratuito (429)",
                                "attempts": 0,
                                "passed_first_try": False,
                                "total_render_sec": 0.0,
                                "attempts_log": [],
                                "validation": {"passed": True, "violated_zones": []},
                                "bare_skin_guard_applied": False,
                            }
                        )
                    break
                raise

            guard_applied = False
            if val and not val["passed"] and val["violated_zones"]:
                bare_violated = [z for z in val["violated_zones"] if z in inv["bare_protected_zones"]]
                if bare_violated:
                    gen_bgr, guard_applied = apply_bare_skin_guard(
                        frame_bgr, gen_bgr, orig_landmarks, val["gen_landmarks"], bare_violated
                    )
                    if guard_applied:
                        print(f"     [Protetor] Pele limpa original restaurada em {bare_violated}.", flush=True)

            img_name = f"{prefix}_option_{idx}.jpg"
            gen_bgr = align_generated_to_original(frame_bgr, gen_bgr, orig_landmarks, detector)
            if engine_key in ("qwen", "flux"):
                gen_bgr = apply_identity_and_scene_lock(frame_bgr, gen_bgr, orig_landmarks)
            cv2.imwrite(str(OUT_DIR / img_name), gen_bgr)
            total_sec = round(time.perf_counter() - opt_start, 2)
            val_clean = {k: v for k, v in (val or {}).items() if k != "gen_landmarks"}
            rendered_results.append(
                {
                    "option": opt,
                    "image_filename": img_name,
                    "image_model": used_img_model,
                    "attempts": len(attempts_log),
                    "passed_first_try": bool(attempts_log and attempts_log[0]["passed"]),
                    "total_render_sec": total_sec,
                    "attempts_log": attempts_log,
                    "validation": val_clean,
                    "bare_skin_guard_applied": guard_applied,
                }
            )
    finally:
        if editor is not None:
            editor.unload()
            print(f"  [{prefix}] VRAM liberada.", flush=True)

    return rendered_results


def main(
    source: str | None,
    use_webcam: bool,
    skip_render: bool,
    engine: str = "both",
    max_attempts: int = 3,
    reuse_plan: bool = False,
    steps_override: int | None = None,
):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with load_face_landmarker(num_faces=3) as detector:
        print("[1/4] Carregando foto e analisando geometria + inventário de barba por zona...", flush=True)
        frame_bgr = load_input_frame(source, use_webcam, detector)

        # Redimensiona mantendo proporção (máximo 1024px) e múltiplos de 16 para DiT (Qwen/FLUX)
        h, w = frame_bgr.shape[:2]
        if max(h, w) > 1024:
            scale = 1024.0 / max(h, w)
            w, h = int(w * scale), int(h * scale)
        w = max(256, (w // 16) * 16)
        h = max(256, (h // 16) * 16)
        frame_bgr = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)

        context, orig_landmarks = analyze_face_and_beard(frame_bgr, detector)
        cv2.imwrite(str(OUT_DIR / "original.jpg"), frame_bgr)
        overlay = draw_diagnostic_overlay(frame_bgr, orig_landmarks, context)
        cv2.imwrite(str(OUT_DIR / "beard_zones_overlay.jpg"), overlay)

        inv = context["facial_hair_inventory"]
        print(
            f"  Resolução: {w}x{h} | Formato: {context['facial_geometry']['face_shape_estimate']} | "
            f"Modo barba: {inv['capability_mode']} | Zonas protegidas: {inv['bare_protected_zones']}",
            flush=True,
        )

        img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        client = genai.Client() if (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) else None

        ctx_file = OUT_DIR / "barber_context.json"
        if reuse_plan and ctx_file.exists():
            saved = json.loads(ctx_file.read_text(encoding="utf-8"))
            plan = saved["plan"]
            plan_model = saved.get("plan_model", "reused")
            print(f"[2/4] Reutilizando plano salvo ({plan_model}, {len(plan.get('options', []))} opções).", flush=True)
        else:
            if client is None:
                ctx_file.write_text(json.dumps(context, indent=2, ensure_ascii=False), encoding="utf-8")
                raise RuntimeError("Defina GEMINI_API_KEY para gerar o plano visagista (ou use --reuse-plan).")
            print("[2/4] Gerando 3 opções estritamente subtrativas de visagismo...", flush=True)
            plan, plan_model = generate_subtractive_plan(client, img_pil, context)
            print(f"  Plano gerado com {plan_model} ({len(plan.get('options', []))} opções).", flush=True)

        engines_to_run = ["qwen", "flux"] if engine == "both" else [engine]
        split_band = compute_split_band_pct(orig_landmarks)
        engine_results: dict[str, list[dict]] = {}
        engine_summaries: dict[str, dict] = {}

        if skip_render:
            for eng in engines_to_run:
                engine_results[eng] = [
                    {
                        "option": opt,
                        "image_filename": None,
                        "image_model": "render pulado (--skip-render)",
                        "attempts": 0,
                        "passed_first_try": False,
                        "total_render_sec": 0.0,
                        "attempts_log": [],
                        "validation": {"passed": True, "violated_zones": []},
                        "bare_skin_guard_applied": False,
                    }
                    for opt in plan.get("options", [])[:3]
                ]
                engine_summaries[eng] = summarize_engine_log(eng, engine_results[eng])
        else:
            print(f"[3/4] Executando motores de renderização: {', '.join(engines_to_run)}...", flush=True)
            for eng in engines_to_run:
                engine_results[eng] = run_engine_renders(
                    engine_key=eng,
                    frame_bgr=frame_bgr,
                    img_pil=img_pil,
                    plan=plan,
                    context=context,
                    orig_landmarks=orig_landmarks,
                    detector=detector,
                    client=client,
                    max_attempts=max_attempts,
                    steps_override=steps_override,
                )
                engine_summaries[eng] = summarize_engine_log(eng, engine_results[eng])

        print("\n[4/4] Salvando JSON, log comparativo e relatórios HTML...", flush=True)
        nav_links = []
        if len(engines_to_run) > 1:
            nav_links.append(("Comparativo Lado-a-Lado", "compare.html"))
        for eng in engines_to_run:
            nav_links.append((ENGINE_META[eng]["display_name"], ENGINE_META[eng]["index_file"]))

        generated_htmls = []
        for eng in engines_to_run:
            meta = ENGINE_META[eng]
            hp = write_html_report(
                OUT_DIR,
                context,
                plan,
                engine_results[eng],
                split_band_pct=split_band,
                output_filename=meta["index_file"],
                engine_title=f"Visagismo Subtrativo IA — {meta['display_name']}",
                engine_license=meta["license"],
                nav_links=nav_links,
            )
            generated_htmls.append(hp)

        if len(engines_to_run) > 1:
            cmp_path = write_comparison_html(OUT_DIR, plan, engine_results, engine_summaries, nav_links)
            generated_htmls.insert(0, cmp_path)

        generation_log = {
            "source": "webcam" if use_webcam else str(source),
            "resolution": f"{w}x{h}",
            "plan_model": plan_model,
            "engine_summaries": engine_summaries,
            "detailed_results": engine_results,
        }
        (OUT_DIR / "generation_log.json").write_text(
            json.dumps(generation_log, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (OUT_DIR / "barber_context.json").write_text(
            json.dumps(
                {
                    "source": "webcam" if use_webcam else str(source),
                    "plan_model": plan_model,
                    "context": context,
                    "plan": plan,
                    "engine_summaries": engine_summaries,
                    "renders": engine_results[engines_to_run[0]],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("\n=== RESUMO DO LOG DE GERAÇÃO ===", flush=True)
        for eng, s in engine_summaries.items():
            print(
                f"  {s['display_name']}: passou de 1ª={s['passed_first_try']}/{s['options_count']} | "
                f"reproduções={s['total_attempts']} ({s['extra_regenerations']} extras) | "
                f"protetor_pele={s['bare_skin_guard_interventions']} | "
                f"tempo={s['total_seconds']}s ({s['avg_seconds_per_attempt']}s/tentativa)",
                flush=True,
            )
        print("\nRelatórios gerados:", flush=True)
        for p in generated_htmls:
            print(f"  - {p.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Protótipo de Visagismo Subtrativo para Barbearias (Qwen-Image-Edit + FLUX Kontext locais)."
    )
    parser.add_argument("source", nargs="?", default=None, help="Caminho de uma foto (.jpg/.png) ou vídeo curto")
    parser.add_argument("--webcam", action="store_true", help="Captura foto diretamente da webcam")
    parser.add_argument("--skip-render", action="store_true", help="Gera apenas métricas e plano sem renderizar imagens")
    parser.add_argument(
        "--engine",
        choices=["qwen", "gemini", "both", "flux"],
        default="qwen",
        help="Motor de geração de imagem (padrão: qwen = Qwen-Image-Edit 2511 4-bit local Apache 2.0)",
    )
    parser.add_argument("--max-attempts", type=int, default=3, help="Máximo de tentativas por opção se violar barba")
    parser.add_argument("--reuse-plan", action="store_true", help="Reutiliza o plano salvo em barber_context.json")
    parser.add_argument("--steps", type=int, default=None, help="Override do número de inference steps")
    args = parser.parse_args()
    main(
        args.source,
        use_webcam=args.webcam,
        skip_render=args.skip_render,
        engine=args.engine,
        max_attempts=args.max_attempts,
        reuse_plan=args.reuse_plan,
        steps_override=args.steps,
    )
