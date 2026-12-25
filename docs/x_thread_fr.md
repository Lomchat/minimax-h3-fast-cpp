# Thread X / Twitter (Français)

> Astuce : attache une courte vidéo MP4 de 5s (avec le son !) au Tweet 1, et une capture propre du tableau de benchmarks au Tweet 2. Remplace `https://github.com/Lomchat/minimax-h3-fast-cpp` après publication.

---

### Tweet 1 (Accroche + Chiffres)
J’ai optimisé MiniMax-H3 20B (vidéo + audio stéréo 32 kHz natif) jusqu’à **4,05 s GPU** pour une vidéo de 5,2 s en 480p — et **8,71 s GPU** pour 10,1 s (plus rapide que le temps réel !) — sur une seule RTX PRO 6000 Blackwell.

Zéro ComfyUI. Zéro PyTorch en inférence. 100 % C++/CUDA via `stable-diffusion.cpp`.
Coût serverless : **~0,005 $ par vidéo**.

Je publie en open-source les 3 patchs CUDA/C++ + l’analyse complète 🧵👇

---

### Tweet 2 (Crédits honnêtes + Benchmarks)
D’abord, énorme crédit à @Lakonik (`pi-H3 1.5` en 2 steps — déjà à 3,81 s sur B200 en PyTorch) et à `leejet/stable-diffusion.cpp` (CUTLASS INT8 ConvRot-256 + Sol-Attention).

Voici les temps mesurés sur une RTX PRO 6000 (96 Go, ~0,001 $/s) après nos patchs C++/CUDA (conteneur chaud) :
- 2,3 s 480p + audio : **1,80 s GPU** (~0,002 $)
- 5,2 s 480p + audio : **4,05 s GPU** / 4,55 s wall (~0,005 $)
- 5,2 s I2VA + audio : **4,68 s GPU** (~0,005 $)
- 10,1 s 480p + audio : **8,71 s GPU** / 9,41 s wall (~0,010 $)
- 5,2 s 720p HD natif + audio : **9,48 s GPU** (~0,011 $)

---

### Tweet 3 (Patch 1 — Audio VAE BigVGAN ×35)
Étape 1 : on a ajouté un profiler GPU par opérateur (`SD_CUDA_PROFILE=1`) dans `ggml-ext.cpp` et trouvé un goulot énorme :

Le BigVGAN Audio VAE FP32 prenait **1 310 ms** pour 5 s de son !
Cause : ~8 200 petits lancements GGML pour `Up2 + SnakeBeta + Down2` + une boucle CUDA scalaire dans `conv-transpose-1d.cu`.

Correctif (PR #1) :
- Kernel CUDA fusionné en mémoire partagée `sd.audio_activation1d.cuda.v1`
- `ConvTranspose1D` via cuBLAS FP32-pedantic + `col2im_1d` sans atomics

Résultat : **1 310 ms → 37,3 ms (×35,1)**, bit-exact FP32 ! Accélère aussi l’Audio VAE de LTX-2 / LTX-2.5.

---

### Tweet 4 (Patch 2 — Sol-H3-VAE ×2,3 + Audio en parallèle)
Étape 2 : le goulot suivant était le décodage vidéo Sol-H3-VAE (**2,39 s** en 5 s 480p, **4,56 s** en 10 s).

Correctif (PR #2) :
- Kernel CUDA fusionné `sd.sol_vae_qkv_rope.cuda.v1` (QKV split + RMSNorm + RoPE en 1 passe → supprime **17 760 nœuds de graphe** et 192 copies `CONT+CONT+CPY` !)
- Super-batching (`max_windows=64`), `SD_SOL_VAE_ATTN=int8` (39,6–42 dB PSNR), FFN non-chunké, fusion SwiGLU biaisée CUTLASS
- 2e stream CUDA dédié (`audio_vae_prefetch`) qui exécute BigVGAN (37 ms) en parallèle du VAE vidéo

Résultat : décodage Vidéo + Audio passé de **3,70 s → 1,05 s** (5 s) et **7,0 s → 2,08 s** (10 s).

---

### Tweet 5 (Patch 3 — Zéro AVI, Zéro Base64)
Étape 3 : la partie CPU/HTTP perdait encore 400 à 800 ms :
- `sd-server` allouait un buffer AVI de ~155 Mo + inversait 51 millions de pixels RGB→BGR sur CPU
- Puis encodait le MP4 en base64 dans un gros JSON de polling

Correctif (PR #3) :
- Pipe direct `rawvideo rgb24` vers `ffmpeg` (`libx264 -preset superfast`) + petit WAV temporaire
- `?omit_media=1` + endpoint binaire brut `/sdcpp/v1/jobs/{id}/media`
- Option `no_audio` par requête

---

### Tweet 6 (Bonus : Retour d’expérience NVFP4 sur Blackwell SM120a)
On a aussi codé un moteur **NVFP4** natif Blackwell SM120a (`cuBLASLt E2M1` + swizzle `SfKMajorAtom` + autotuner 8 heuristiques) :
**1 527 TFLOPS** en microbenchmark (×1,82 face à INT8 à 841 TFLOPS) !

Pourquoi on l’a laissé désactivé en prod ?
1. L’épilogue SwiGLU séparé en BF16 fait 885 Mo d’aller-retour HBM par step (gain réel limité à -0,26 s sur 5 s)
2. En distillation 2 steps, le FP4 introduit un léger grain (+12 % de bitrate MP4)

Le code NVFP4 + le post-mortem complet sont dans le repo pour ceux qui voudraient pousser l’épilogue fusionné CUTLASS 4.x !

---

### Tweet 7 (Lien Repo + PRs)
Tout est open-source (MIT) et reproductible :
- 3 patchs propres et indépendants pour `stable-diffusion.cpp` + `ggml`
- Script de pré-merge `MiniMax-H3 + pi-H3 1.5` + quantification exacte Hadamard-256 `INT8 ConvRot`
- Worker serverless Modal (`RTX PRO 6000` + GPU Snapshot) + mini interface web FastAPI

Repo GitHub : https://github.com/Lomchat/minimax-h3-fast-cpp
Les PRs upstream sont déjà ouvertes : `leejet/ggml#31` et `leejet/stable-diffusion.cpp#2726`–`#2729` !
