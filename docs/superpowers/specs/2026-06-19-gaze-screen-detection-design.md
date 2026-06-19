# Spec — Protótipo descartável: olhando-pra-tela vs fora-da-tela

**Data:** 2026-06-19
**Status:** draft (aguardando revisão do usuário)
**Escopo:** throwaway / proof-of-concept. Construído pra ser testado e descartado rápido.

## Objetivo

Validar uma única tese com o mínimo de código: **um modelo de gaze appearance-based
(CNN, classe MobileGaze/L2CS) dá uma direção de olhar utilizável e robusta a movimento
de cabeça** — o ponto fraco do protótipo geométrico atual (`main.py`).

Saída do protótipo: classificação **binária ao vivo** — o usuário está **olhando pra
tela** ou **fora da tela** — sobreposta no feed da webcam.

Critério de sucesso (qualitativo, é um throwaway):
1. Roda na webcam do PC em tempo real (mede e mostra FPS/latência).
2. Acerta ON/OFF quando olho pra tela vs desvio o olhar.
3. Dá pra **sentir** se o CNN segura melhor com a cabeça mexendo do que o `main.py` geométrico.

Se passar → evolui pro DMS de verdade (gaze-off-road). Se não → descarta sem dó.

## Não-objetivos (cortados de propósito)

- Máquina de estado / alertas escalonados (WARN/ALERT/ESCALATE) — **não**.
- Contexto de direção / cone "estrada" — aqui é só tela.
- Arquitetura modular (capture.py, overlay.py, ...) — **não**, é um script só.
- EventLog, persistência, testes formais (TDD) — **não**.
- Fadiga, distração, rPPG, port pra RPi/ESP32 — fases futuras, fora daqui.
- A/B formal contra o modelo geométrico — opcional, manual, sem infra.

## Abordagem

**Um único script** `gaze_screen.py`. Reusa o `.venv` existente (+ `onnxruntime`).

Pipeline por frame:

```
webcam (OpenCV)
   → inferência end-to-end do repo de gaze (detector de face + CNN, caixa-preta)
   → (yaw, pitch) do olhar
   → decisão binária: dentro do cone calibrado da tela?  → ON / OFF
   → overlay: ON SCREEN / OFF SCREEN + valores de gaze + FPS
```

**Decisão de design importante:** usar a **inferência end-to-end fornecida pelo repo**
(`yakhyo/gaze-estimation`) como caixa-preta — detector de face + crop + normalização +
CNN. Motivo: o pré-processamento (crop, resize, normalização) **tem que casar** com o
que o modelo viu no treino; reinventar isso com nosso MediaPipe introduz bug silencioso
de acurácia. Então o MediaPipe atual **não** é usado aqui.

## Componentes (tudo num arquivo)

1. **Captura** — `cv2.VideoCapture(0)`, loop.
2. **Estimador de gaze** — wrapper de inferência do repo yakhyo (ONNX). Entrada: frame.
   Saída: `(yaw, pitch)` em graus, coords da câmera. Se não detecta face → sem decisão
   (mostra "NO FACE", não chuta).
3. **Calibração da tela** — tecla `C`: olhe pro centro da tela e segure ~1s; grava a
   mediana de `(yaw, pitch)` como neutro. Persiste num JSON simples ao lado do script.
4. **Decisão binária** — `ON` se `|yaw−yaw0| ≤ TH_YAW` **e** `|pitch−pitch0| ≤ TH_PITCH`,
   senão `OFF`. Defaults: `TH_YAW ≈ 20°`, `TH_PITCH ≈ 15°` (ajustáveis por constante no topo).
5. **Debounce mínimo** — exige ~3 frames consecutivos na nova classe antes de trocar o
   rótulo exibido, só pra não piscar. Sem timer, sem histerese elaborada.
6. **Overlay** — texto grande ON SCREEN (verde) / OFF SCREEN (vermelho) / NO FACE (cinza),
   + `yaw/pitch` numéricos + FPS. Tecla `Q` sai.

## Tratamento de erro

- Sem face → rótulo `NO FACE`, congela a última decisão (não chuta ON nem OFF).
- Falha ao carregar o `.onnx` → erro claro no startup e sai.

## Riscos / a confirmar ao implementar

1. **Disponibilidade do ONNX no repo yakhyo não verificada.** Plano B: exportar do
   checkpoint PyTorch; plano C: trocar pro L2CS-Net (mesma saída yaw/pitch).
2. **Sinal/range do pitch pra olhar pra baixo** — confirmar empiricamente na calibração.
3. **Latência no PC** — medir desde o primeiro dia (informa hardware edge depois).

## Estrutura de arquivos

```
gaze_fatigue/
  main.py                 # intocado (referência do modelo geométrico)
  gaze_screen.py          # NOVO — o protótipo inteiro
  models/mobilegaze.onnx  # peso baixado
  gaze_screen_calib.json  # neutro da tela (gitignored)
```
