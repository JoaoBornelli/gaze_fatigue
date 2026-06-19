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