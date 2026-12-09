# gaze_fatigue

Experimento de **gaze estimation** (estimar para onde o usuário está olhando) usando
apenas webcam + MediaPipe Face Landmarker. Construído passo a passo, validando cada
componente visualmente antes do próximo.

## Como rodar

```bash
.venv/bin/python main.py
```

Dependências (já no `.venv`): `mediapipe`, `opencv-python`, `numpy`.
O modelo `face_landmarker.task` está no repo (copiado do projeto rPPG_Estudo).

### Teclas

| Tecla | Função |
|---|---|
| `C` | Calibra o **neutro por olho** (angle kappa): de frente, olhando pra lente da câmera |
| `V` | Auto-calibra a **paralaxe vertical**: acene "sim-sim" por ~5s olhando pra lente |
| `P` | **Calibração de tela** 9 pontos: olhe para cada alvo até avançar |
| `G` | **Coleta com alvo em mm**: escala da íris, os 9 pontos do `P` e 3 blocos de 30 alvos sorteados (cabeça parada, em movimento, distância variável). Responda a seta com `F` (esquerda) ou `J` (direita). Grava a sessão e mostra o erro do modelo atual |
| `Q` | Sai |

A janela abre em tela cheia. O app mostra na tela as instruções de cada etapa e a tecla a apertar.

A calibração persiste em `calibration.json` (gitignored — é estado pessoal,
por usuário/câmera).

As sessões do `G` ficam em `sessions/<AAAAMMDD-HHMMSS>/` (gitignored — os recortes
do rosto são dado pessoal): `meta.json`, `targets.csv`, `frames.csv`, `faces/`,
`landmarks.npy`, `head_matrix.npy` e `report.json`.

## O modelo

Modelo geométrico de **globo ocular 3D** (model-based gaze estimation):

1. **Frame da cabeça** — eixos right/down/forward extraídos da *facial
   transformation matrix* do MediaPipe (rotação 3D real da cabeça).
2. **Esfera ocular** — por olho: centro = ponto médio dos cantos ósseos do olho,
   empurrado para dentro da cabeça ao longo da normal do rosto.
3. **Íris na esfera** — x,y do landmark da íris; **z recuperado pela equação da
   esfera** (a íris está na superfície por definição).
4. **Raio de olhar** — `normalize(íris − centro_da_esfera)`. A compensação de
   cabeça é consequência geométrica, não uma subtração calibrada na mão.
5. **Ponto na tela** — interseção raio↔plano da tela + mapa afim calibrado (9 pontos).

## Conhecimentos adquiridos

Lições do desenvolvimento, na ordem em que doeram:

- **O z dos landmarks do MediaPipe não é confiável.** É comprimido e ruidoso.
  Derivar os eixos da cabeça da geometria dos landmarks faz os eixos nunca
  saírem do plano da imagem (a seta "right" nunca encurta no yaw). A fonte
  correta de orientação é a **facial transformation matrix** (colunas do bloco
  3×3 de rotação = eixos da cabeça em espaço de câmera).
- **Nunca usar o z da íris.** Em vez disso, recuperar o z pela equação da
  esfera usando os x,y (precisos): `z = centro_z − √(r² − dx² − dy²)`.
  Sem isso o ângulo do raio fica achatado e o olho "não move" o gaze.
- **Hacks 2D de offset de íris não separam cabeça de olho.** Subtrair
  yaw/pitch escalados do offset 2D da íris exige ganhos mágicos e nunca fecha.
  O modelo 3D resolve por construção.
- **Ancorar a esfera nos cantos ósseos** (interno/externo), nunca nas
  pálpebras — piscar/franzir desloca topo/baixo do olho, os cantos não.
- **A profundidade do centro precisa ser por eixo.** Empiricamente
  `depth_h ≈ 0.7` e `depth_v ≈ 0.18` (em múltiplos do raio). O vertical é
  muito mais raso porque o y da íris é amortecido pela oclusão das pálpebras.
- **Auto-calibração por regressão funciona.** O erro residual vertical é
  `b·sin(pitch)` quando a profundidade está errada por `b` — gravar pares
  (pitch, resíduo) durante um aceno e ajustar a reta dá a correção exata
  (tecla `V`; convergiu em ~2 iterações).
- **Angle kappa é real e por olho.** O eixo visual não passa pelo centro
  geométrico da fenda ocular; sem calibrar o neutro por olho (tecla `C`)
  as setas divergem ("vesgo"). O offset é armazenado no frame da cabeça
  para girar junto com ela.
- **Calibrar tela mapeando só a direção do olhar quebra com translação da
  cabeça.** A feature correta é a interseção do raio com o plano da tela:
  `s = origem_xy + f·tan(ângulo)` (f ≈ 0.9·largura ≈ webcam de ~60° FOV).
  O mapa afim absorve a escala restante.
- **Protocolos de validação que não exigem olhar pra tela**: olhando pra
  lente, a íris deve coincidir com o polo frontal da esfera — feedback por
  cor de borda (visão periférica) e por regressão gravada, porque quem olha
  pra lente não vê a imagem.

## Estado atual / limitações

Funcional como protótipo: o ponto segue o olhar e os raios por olho são
coerentes. **Limitação principal: a precisão degrada com a cabeça em
movimento** — a compensação geométrica reduz mas não elimina o erro.

Causas prováveis ainda não tratadas:

- Projeção ortográfica (ignoramos perspectiva real da câmera)
- Distância câmera↔rosto tratada como constante (poderia ser estimada pela
  distância interocular)
- Ruído de pixel na íris amplificado pelo braço curto do raio (~20px)

## Próximos passos possíveis

- Compensar variação de distância via distância interocular
- Projeção perspectiva real (intrínsecos da câmera)
- Comparar com modelos appearance-based (L2CS-Net, ETH-XGaze, MPIIGaze) como
  baseline — são mais robustos a pose de cabeça e rodam em CPU
- Suavização melhor que EMA (One Euro Filter)
