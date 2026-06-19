# Gaze Screen Detection (throwaway) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Protótipo descartável num único script que mostra ao vivo se o usuário está olhando pra tela (ON SCREEN) ou fora (OFF SCREEN), usando um CNN de gaze appearance-based.

**Architecture:** Loop de webcam (OpenCV) → inferência end-to-end do repo `yakhyo/gaze-estimation` (caixa-preta: detector de face + CNN) → `(yaw, pitch)` → classificação binária contra um neutro calibrado → overlay. Tudo em `gaze_screen.py`.

**Tech Stack:** Python 3 (`.venv` existente), OpenCV, `onnxruntime`, repo `yakhyo/gaze-estimation` (MobileGaze). Fallback: L2CS-Net.

## Global Constraints

- **Arquivo único:** todo o protótipo em `gaze_screen.py` (sem módulos). Exceção: um teste mínimo em `tests/test_decision.py`.
- **`main.py` é intocável** — referência do modelo geométrico, não mexer.
- **Modelo como caixa-preta:** usar a inferência end-to-end do repo (detector + crop + normalização + CNN). NÃO plugar o MediaPipe atual — o pré-processamento tem que casar com o treino.
- **Sem face → nunca chutar:** mostra `NO FACE`, congela a última decisão.
- **Tempo por relógio** (`time.monotonic()`), não por contagem de frames.
- **Thresholds default:** `TH_YAW = 20.0°`, `TH_PITCH = 15.0°` (constantes no topo do script).
- **Persistência da calibração:** `gaze_screen_calib.json` ao lado do script (gitignored).
- **Convenção de commit do repo:** commitar só quando o usuário pedir, mensagens Conventional Commits, **sem** `Co-Authored-By`. Os passos de commit abaixo são sugestões de ponto de parada.

---

## File Structure

- Create: `gaze_screen.py` — protótipo inteiro (loop, backend de gaze, calibração, decisão, overlay).
- Create: `spike_gaze.py` — script descartável do spike (Task 1); pode ser apagado depois.
- Create: `tests/test_decision.py` — teste da lógica pura de decisão + debounce.
- Create: `models/mobilegaze.onnx` — peso baixado (Task 1).
- Modify: `.gitignore` — adicionar `gaze_screen_calib.json`, `models/`, `spike_gaze.py`.
- Runtime: `gaze_screen_calib.json` — gerado em runtime.

---

### Task 1: Spike — confirmar a API real do modelo de gaze

Objetivo: eliminar o maior risco (API não verificada) ANTES de escrever integração. Descobrir como o repo expõe inferência, o formato de saída e a convenção de coordenadas. Deliverable: `spike_gaze.py` que imprime `(yaw, pitch)` de UM frame da webcam + anotações no topo do arquivo.

**Files:**
- Create: `spike_gaze.py`
- Create: `models/mobilegaze.onnx`

**Interfaces:**
- Produces: conhecimento documentado (comentário no topo de `spike_gaze.py`) — a assinatura exata da função/classe de inferência, o tipo de retorno (graus vs radianos; ordem yaw/pitch; sinal do pitch pra cima/baixo), e o caminho do peso. A Task 3 consome isso.

- [ ] **Step 1: Instalar a dependência e obter o repo**

```bash
cd /home/joaobornelli/Documents/Project/gaze_fatigue
.venv/bin/pip install onnxruntime
# Clonar pra inspecionar a API (fora do repo do projeto, em /tmp ou irmão):
git clone https://github.com/yakhyo/gaze-estimation /tmp/yakhyo-gaze
```

- [ ] **Step 2: Localizar o entrypoint de inferência e o(s) peso(s)**

Ler o `README.md` e o script de demo/inferência do repo (`main.py`, `detect.py`, `inference.py` ou similar). Anotar:
- A função/classe que recebe um frame (`np.ndarray` BGR) e devolve gaze.
- Onde baixar o `.onnx` (release/gdown do repo) → salvar em `models/mobilegaze.onnx`.
- Se o detector de face está embutido (esperado) ou se precisa passar um crop.

Verificação: existe um caminho documentado pra rodar inferência num frame. Se **não houver ONNX publicado**, registrar e seguir o plano B no Step 4.

- [ ] **Step 3: Escrever o spike**

```python
# spike_gaze.py
# ANOTAÇÕES (preencher com o que foi descoberto no repo):
#   - API de inferência: <ex.: from <pkg> import GazeEstimator; est.estimate(frame)>
#   - Retorno: <ex.: (yaw, pitch) em GRAUS, yaw>0 = olhar p/ direita, pitch>0 = p/ cima>
#   - Peso: models/mobilegaze.onnx
#   - Detector de face: <embutido? sim/não>
import cv2
# import do repo conforme descoberto no Step 2

cap = cv2.VideoCapture(0)
ok, frame = cap.read()
assert ok, "webcam não abriu"

# Chamada de inferência conforme a API real descoberta (exemplo a ajustar):
# est = GazeEstimator(weights="models/mobilegaze.onnx")
# result = est.estimate(frame)   # -> (yaw, pitch) ou None se sem face
# print("gaze:", result)

cap.release()
```

- [ ] **Step 4: Rodar e observar (plano B se falhar)**

Run: `.venv/bin/python spike_gaze.py`
Esperado: imprime um par `(yaw, pitch)` numérico. Olhe pra câmera e pra longe rodando algumas vezes — os números devem mudar de forma coerente.

Plano B (se o ONNX/repo não funcionar): trocar pro **L2CS-Net** (`Ahmednull/L2CS-Net`), mesma saída yaw/pitch. Documentar a troca no topo de `spike_gaze.py`. O resto do plano não muda (Task 3 só adapta o corpo de `estimate_gaze`).

- [ ] **Step 5: (opcional) Commit do material baixado**

```bash
# models/ e spike_gaze.py vão no .gitignore (Task 2), então normalmente nada a commitar aqui.
```

---

### Task 2: Esqueleto — loop de webcam + overlay + FPS

Deliverable: janela ao vivo da webcam com contador de FPS e saída no `Q`. Nenhum gaze ainda.

**Files:**
- Create: `gaze_screen.py`
- Modify: `.gitignore`

**Interfaces:**
- Produces: o loop principal e o helper de overlay `draw_overlay(frame, lines, color)` que a Task 3/5 reusam.

- [ ] **Step 1: Atualizar `.gitignore`**

Adicionar ao final de `.gitignore`:

```
gaze_screen_calib.json
models/
spike_gaze.py
```

- [ ] **Step 2: Escrever o esqueleto**

```python
# gaze_screen.py — protótipo descartável: olhando-pra-tela vs fora-da-tela
import time
import cv2

TH_YAW = 20.0      # graus de tolerância horizontal a partir do neutro
TH_PITCH = 15.0    # graus de tolerância vertical a partir do neutro
DEBOUNCE_FRAMES = 3
CALIB_PATH = "gaze_screen_calib.json"

def draw_overlay(frame, lines, color):
    """Desenha uma pilha de linhas de texto no canto superior esquerdo."""
    y = 40
    for i, text in enumerate(lines):
        scale = 1.4 if i == 0 else 0.6
        thick = 3 if i == 0 else 1
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        y += 50 if i == 0 else 26
    return frame

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Não consegui abrir a webcam (índice 0).")
    last = time.monotonic()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.monotonic()
        dt = now - last
        last = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
        draw_overlay(frame, ["WEBCAM OK", f"FPS: {fps:4.1f}"], (200, 200, 200))
        cv2.imshow("gaze_screen", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Rodar e observar**

Run: `.venv/bin/python gaze_screen.py`
Esperado: janela da webcam abre, mostra "WEBCAM OK" e FPS estável; `Q` fecha.

- [ ] **Step 4: (opcional) Commit**

```bash
git add gaze_screen.py .gitignore
git commit -m "feat(gaze-screen): webcam loop + overlay skeleton"
```

---

### Task 3: Backend de gaze — adapter `estimate_gaze`

Deliverable: overlay mostra `yaw`/`pitch` numéricos por frame, ou `NO FACE`. O corpo do adapter vem do que a Task 1 descobriu.

**Files:**
- Modify: `gaze_screen.py`

**Interfaces:**
- Consumes: a API de inferência documentada na Task 1.
- Produces: `estimate_gaze(frame) -> tuple[float, float] | None` — `(yaw, pitch)` em graus, ou `None` se nenhuma face. A Task 5 consome isso.

- [ ] **Step 1: Adicionar o adapter e inicialização do modelo no topo de `gaze_screen.py`**

Usando a assinatura real anotada na Task 1. Forma esperada (ajustar import/chamada ao que o repo expõe):

```python
# --- backend de gaze (caixa-preta do repo yakhyo/gaze-estimation) ---
# Ajustar este import e a chamada conforme documentado em spike_gaze.py (Task 1).
from <pkg_descoberto_na_task1> import GazeEstimator   # nome real vem da Task 1

_ESTIMATOR = GazeEstimator(weights="models/mobilegaze.onnx")

def estimate_gaze(frame):
    """Frame BGR -> (yaw, pitch) em graus, ou None se nenhuma face detectada."""
    result = _ESTIMATOR.estimate(frame)   # ajustar ao retorno real (pode ser lista p/ N faces)
    if result is None:
        return None
    yaw, pitch = result            # ajustar unpack à ordem/forma reais (Task 1)
    return float(yaw), float(pitch)
```

Nota: se a API real devolver radianos, converter aqui (`math.degrees`). Se devolver lista de faces, pegar a primeira / a maior. Manter TODA a normalização dentro deste adapter — o resto do script só vê `(yaw, pitch)` em graus.

- [ ] **Step 2: Chamar o adapter no loop e mostrar os números**

Substituir o bloco `draw_overlay(...)` da Task 2 dentro do loop por:

```python
        gaze = estimate_gaze(frame)
        if gaze is None:
            draw_overlay(frame, ["NO FACE", f"FPS: {fps:4.1f}"], (160, 160, 160))
        else:
            yaw, pitch = gaze
            draw_overlay(frame, ["TRACKING", f"yaw:   {yaw:+6.1f}", f"pitch: {pitch:+6.1f}", f"FPS: {fps:4.1f}"], (0, 220, 0))
```

- [ ] **Step 3: Rodar e observar**

Run: `.venv/bin/python gaze_screen.py`
Esperado: olhando pra câmera, `yaw`/`pitch` ≈ próximos de um valor neutro; virando o olhar/cabeça, mudam de forma coerente; cobrindo o rosto → `NO FACE`. **Anotar o sinal do pitch ao olhar pra baixo** (confirma o risco #2 da spec).

- [ ] **Step 4: (opcional) Commit**

```bash
git add gaze_screen.py
git commit -m "feat(gaze-screen): integrate appearance-based gaze backend"
```

---

### Task 4: Calibração do neutro da tela (tecla C)

Deliverable: tecla `C` grava o neutro (mediana de ~1s olhando pro centro da tela), persiste em JSON e recarrega no startup.

**Files:**
- Modify: `gaze_screen.py`

**Interfaces:**
- Consumes: `estimate_gaze(frame)` (Task 3).
- Produces: `load_calib() -> tuple[float,float] | None`, `save_calib(yaw0, pitch0)`, e a variável de estado `calib` (o par neutro ou `None`). A Task 5 consome `calib`.

- [ ] **Step 1: Adicionar persistência e coleta de calibração**

No topo do arquivo (após os imports):

```python
import json, statistics

def load_calib():
    try:
        with open(CALIB_PATH) as f:
            d = json.load(f)
        return float(d["yaw0"]), float(d["pitch0"])
    except (FileNotFoundError, KeyError, ValueError):
        return None

def save_calib(yaw0, pitch0):
    with open(CALIB_PATH, "w") as f:
        json.dump({"yaw0": yaw0, "pitch0": pitch0}, f)

def calibrate(cap, duration=1.0):
    """Coleta gaze por `duration`s e retorna a mediana (yaw0, pitch0) ou None."""
    yaws, pitches = [], []
    t_end = time.monotonic() + duration
    while time.monotonic() < t_end:
        ok, frame = cap.read()
        if not ok:
            continue
        g = estimate_gaze(frame)
        if g is not None:
            yaws.append(g[0]); pitches.append(g[1])
        cv2.putText(frame, "CALIBRANDO... olhe pro centro da tela", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow("gaze_screen", frame)
        cv2.waitKey(1)
    if not yaws:
        return None
    return statistics.median(yaws), statistics.median(pitches)
```

- [ ] **Step 2: Carregar calib no início e tratar a tecla C no loop**

No início de `main()`, após abrir `cap`:

```python
    calib = load_calib()
```

No loop, trocar o tratamento de tecla por:

```python
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            new = calibrate(cap)
            if new is not None:
                calib = new
                save_calib(*calib)
```

- [ ] **Step 3: Rodar e observar**

Run: `.venv/bin/python gaze_screen.py`
Esperado: aperta `C`, vê "CALIBRANDO...", e cria/atualiza `gaze_screen_calib.json`. Reabrir o app recarrega o neutro.

- [ ] **Step 4: (opcional) Commit**

```bash
git add gaze_screen.py
git commit -m "feat(gaze-screen): one-key screen-center calibration with persistence"
```

---

### Task 5: Decisão binária ON/OFF + debounce (com teste)

Deliverable: overlay mostra `ON SCREEN` (verde) / `OFF SCREEN` (vermelho) / `NO FACE` (cinza), estável (sem piscar). É a única lógica testada.

**Files:**
- Modify: `gaze_screen.py`
- Create: `tests/test_decision.py`

**Interfaces:**
- Consumes: `calib` (Task 4), `estimate_gaze` (Task 3), constantes `TH_YAW`/`TH_PITCH`/`DEBOUNCE_FRAMES`.
- Produces: `classify(gaze, calib, th_yaw, th_pitch) -> "ON" | "OFF" | "NO_FACE"` e a classe `Debouncer`.

- [ ] **Step 1: Escrever o teste da lógica pura**

```python
# tests/test_decision.py
from gaze_screen import classify, Debouncer

CALIB = (0.0, 0.0)

def test_olhar_no_centro_e_ON():
    assert classify((2.0, -3.0), CALIB, 20.0, 15.0) == "ON"

def test_yaw_alem_do_limiar_e_OFF():
    assert classify((25.0, 0.0), CALIB, 20.0, 15.0) == "OFF"

def test_pitch_baixo_alem_do_limiar_e_OFF():
    assert classify((0.0, -20.0), CALIB, 20.0, 15.0) == "OFF"

def test_sem_gaze_e_NO_FACE():
    assert classify(None, CALIB, 20.0, 15.0) == "NO_FACE"

def test_sem_calib_e_NO_FACE():
    assert classify((0.0, 0.0), None, 20.0, 15.0) == "NO_FACE"

def test_debounce_segura_troca_ate_N_frames():
    d = Debouncer(n=3)
    assert d.update("ON") == "ON"            # primeiro valor fixa imediato
    assert d.update("OFF") == "ON"           # 1 frame OFF — ainda ON
    assert d.update("OFF") == "ON"           # 2 frames OFF — ainda ON
    assert d.update("OFF") == "OFF"          # 3 frames OFF — troca

def test_debounce_reseta_se_oscila():
    d = Debouncer(n=3)
    d.update("ON")
    d.update("OFF"); d.update("OFF")
    assert d.update("ON") == "ON"            # voltou — contador zera
    assert d.update("OFF") == "ON"           # recomeça a contagem
```

- [ ] **Step 2: Rodar o teste e ver falhar**

Run: `.venv/bin/python -m pytest tests/test_decision.py -v`
Esperado: FALHA com `ImportError` / `cannot import name 'classify'`.

- [ ] **Step 3: Implementar `classify` e `Debouncer` em `gaze_screen.py`**

```python
def classify(gaze, calib, th_yaw, th_pitch):
    """Retorna 'ON', 'OFF' ou 'NO_FACE'."""
    if gaze is None or calib is None:
        return "NO_FACE"
    yaw, pitch = gaze
    yaw0, pitch0 = calib
    on = abs(yaw - yaw0) <= th_yaw and abs(pitch - pitch0) <= th_pitch
    return "ON" if on else "OFF"

class Debouncer:
    """Só troca o rótulo exibido após `n` frames consecutivos no novo valor.
    NO_FACE não dispara contagem — congela o último rótulo estável."""
    def __init__(self, n=3):
        self.n = n
        self.stable = None
        self._cand = None
        self._count = 0
    def update(self, label):
        if label == "NO_FACE":
            return self.stable if self.stable is not None else "NO_FACE"
        if self.stable is None:
            self.stable = label
            self._cand, self._count = label, 0
            return self.stable
        if label == self.stable:
            self._cand, self._count = label, 0
            return self.stable
        if label == self._cand:
            self._count += 1
        else:
            self._cand, self._count = label, 1
        if self._count >= self.n:
            self.stable = label
            self._count = 0
        return self.stable
```

- [ ] **Step 4: Rodar o teste e ver passar**

Run: `.venv/bin/python -m pytest tests/test_decision.py -v`
Esperado: todos PASS.

- [ ] **Step 5: Ligar decisão + debounce no loop e colorir o overlay**

Em `main()`, antes do loop: `deb = Debouncer(DEBOUNCE_FRAMES)`.
No loop, substituir o bloco de overlay da Task 3 por:

```python
        gaze = estimate_gaze(frame)
        label = deb.update(classify(gaze, calib, TH_YAW, TH_PITCH))
        if label == "ON":
            color, head = (0, 220, 0), "ON SCREEN"
        elif label == "OFF":
            color, head = (0, 0, 230), "OFF SCREEN"
        else:
            color, head = (160, 160, 160), "NO FACE"
        g_txt = "yaw/pitch: --" if gaze is None else f"yaw:{gaze[0]:+6.1f}  pitch:{gaze[1]:+6.1f}"
        cal_txt = "CALIBRADO" if calib else "aperte C p/ calibrar"
        draw_overlay(frame, [head, g_txt, cal_txt, f"FPS: {fps:4.1f}"], color)
```

- [ ] **Step 6: Rodar e observar (validação final do throwaway)**

Run: `.venv/bin/python gaze_screen.py`
Esperado: calibra com `C`; olhando pra tela = `ON SCREEN` verde; desviando o olhar / olhando pra baixo = `OFF SCREEN` vermelho; rosto coberto = `NO FACE`; sem piscar entre os estados. **Mexer a cabeça enquanto olha pra tela** — se continuar `ON SCREEN` de forma estável, a tese (CNN robusto a pose) está validada.

- [ ] **Step 7: (opcional) Commit**

```bash
git add gaze_screen.py tests/test_decision.py
git commit -m "feat(gaze-screen): binary on/off-screen decision with debounce + tests"
```

---

## Notas de validação (não são tarefas)

- Comparar informalmente com `main.py` (modelo geométrico): rodar os dois e mexer a cabeça. Se o CNN segura `ON SCREEN` e o geométrico "vesga", a tese está confirmada — registrar no README.
- Anotar a latência/FPS observada — é o insumo pra decidir o tier de hardware edge (RPi 4/5 ± Coral/Hailo) numa fase futura.
- Se `OFF SCREEN` dispara fácil demais ao olhar pra tela inteira (cantos), afrouxar `TH_YAW`/`TH_PITCH`. Se não detecta desvio óbvio, apertar.
