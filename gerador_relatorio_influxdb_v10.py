#!/usr/bin/env python3
"""
SISTEMA DE DIAGNÓSTICO VIA MACHINE LEARNING (ISOLATION FOREST) - VERSÃO 9
===================================================================================
Bancada de Ensaios Automazoom — TCC SENAI Automação Industrial

Características da Versão 9 (Atualizada):
- Motor analítico baseado em Machine Learning não supervisionado (Isolation Forest +
  StandardScaler), avaliando 4 variáveis dinâmicas da malha fechada.
- Consolidação histórica da tag 'padrao': busca todos os intervalos gravados no InfluxDB
  e utiliza a média entre todas as bateladas padrão como baseline de referência.
- Tratamento robusto do CSV anotado do InfluxDB v2 (cabeçalhos repetidos e timestamps mistos).
"""

import io
import os
import argparse
import shutil
from datetime import datetime
import requests
import pandas as pd
import numpy as np
import socket
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Imports do ReportLab para geração de PDF
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Flowable
)

# ==============================================================================
# 1. CONFIGURAÇÕES DE CAMINHOS, INFLUXDB E VARIÁVEIS DO MODELO ML
# ==============================================================================
if os.path.exists("/workspace/out") and os.path.exists("/workspace/scratch"):
    SCRATCH_DIR = "/workspace/scratch"
    OUT_DIR = "/workspace/out"
else:
    SCRATCH_DIR = os.path.abspath("./scratch")
    OUT_DIR = os.path.abspath("./out")

os.makedirs(SCRATCH_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)



def obter_influx_url():
    url_env = os.getenv("INFLUX_URL")
    if url_env and "influxdb_clp" not in url_env:
        return url_env
    try:
        socket.gethostbyname("influxdb_clp")
        return "http://influxdb_clp:8086"
    except socket.gaierror:
        return "http://localhost:8086"

INFLUX_URL = obter_influx_url()
INFLUX_ORG = os.getenv("INFLUX_ORG", "SENAI_TTAUT")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET", "DADOS_AUTOMAZOOM")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "TOKEN_TCC_SENAI_AUTOMACAO")

# Vetor de características para o modelo Isolation Forest
FEATURE_COLUMNS = ["velocidade_real", "pressao_pn2594", "nivel", "erro_nivel"]

# Compatibilidade universal para cálculo trapezoidal de integrais (NumPy 1.x e 2.x)
trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))

# Paleta de Cores Industrial
COLORS = {
    "primary": HexColor("#1A365D"),         # Azul Escuro Institucional
    "secondary": HexColor("#2B6CB0"),       # Azul Técnico
    "dark": HexColor("#1A202C"),            # Quase Preto para Valores Destacados
    "body": HexColor("#2D3748"),            # Cinza Escuro para Texto
    "muted": HexColor("#718096"),           # Cinza Neutro para Legendas/Metadados
    "bg_alt": HexColor("#F7FAFC"),          # Fundo Alternado de Tabela
    "bg_header_box": HexColor("#EDF2F7"),   # Fundo de Destaque
    "border": HexColor("#CBD5E0"),          # Bordas Técnicas
    "white": HexColor("#FFFFFF"),
    "status_normal": HexColor("#2F855A"),   # Verde Nominal
    "status_warning": HexColor("#C05621"),  # Laranja Atenção
    "status_critical": HexColor("#C53030"), # Vermelho Crítico
    "bg_normal": HexColor("#F0FFF4"),
    "bg_warning": HexColor("#FFFAF0"),
    "bg_critical": HexColor("#FFF5F5"),
}


# ==============================================================================
# 2. SEPARAÇÃO DINÂMICA DE BATELADAS E CONSULTA AO INFLUXDB
# ==============================================================================
def separar_bateladas_continuas(df, max_intervalo_segundos=5, min_amostras=3):
    """
    Divide uma série temporal em uma lista de DataFrames, onde cada elemento
    corresponde a uma batelada contínua separada por pausas > max_intervalo_segundos.
    """
    if df.empty or "_time" not in df.columns:
        return []

    df = df.sort_values("_time").reset_index(drop=True)
    deltas = df["_time"].diff().dt.total_seconds()
    pontos_de_corte = df.index[deltas > max_intervalo_segundos].tolist()

    indices = [0] + pontos_de_corte + [len(df)]
    bateladas = []
    for i in range(len(indices) - 1):
        trecho = df.iloc[indices[i]:indices[i + 1]].reset_index(drop=True)
        if len(trecho) >= min_amostras:
            bateladas.append(trecho)

    if not bateladas and not df.empty:
        bateladas.append(df)

    return bateladas


def buscar_dados_influx(tipo_ensaio="padrao", todas_bateladas=False):
    """
    Consulta todo o histórico do InfluxDB v2 via Flux Query.
    - Se todas_bateladas=True (ex.: 'padrao'), retorna a lista de todos os intervalos encontrados.
    - Se todas_bateladas=False (ex.: 'perturbacao'), retorna apenas o último intervalo contínuo.
    """
    query = f'''
    from(bucket: "{INFLUX_BUCKET}")
      |> range(start: 1970-01-01T00:00:00Z)
      |> filter(fn: (r) => r["_measurement"] == "dado" or r["equipamento"] == "automazoom")
      |> filter(fn: (r) => r["tipo_ensaio"] == "{tipo_ensaio}")
      |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
      |> sort(columns: ["_time"])
    '''
    headers = {
        "Authorization": f"Token {INFLUX_TOKEN}",
        "Content-Type": "application/vnd.flux",
        "Accept": "application/csv",
    }

    try:
        url = f"{INFLUX_URL}/api/v2/query?org={INFLUX_ORG}"
        response = requests.post(url, headers=headers, data=query, timeout=15)

        if response.status_code == 200 and len(response.text.strip()) > 0:
            df = pd.read_csv(io.StringIO(response.text), comment="#", low_memory=False)

            if not df.empty and "_time" in df.columns:
                # Remove linhas de cabeçalho repetidas emitidas pelo CSV anotado do InfluxDB
                df = df[df["_time"].astype(str).str.strip() != "_time"].copy()

                # Converte timestamps mistos (com e sem milissegundos) de forma segura
                df["_time"] = pd.to_datetime(df["_time"], format="mixed", utc=True, errors="coerce")
                df = df.dropna(subset=["_time"]).sort_values("_time").reset_index(drop=True)

                if not df.empty:
                    # Garante tipagem numérica nas colunas de processo
                    colunas_numericas = [
                        "velocidade_real", "velocidade_comandada", "pressao_pn2594",
                        "nivel", "setpoint_nivel", "temperatura", "tempo_estabilizacao"
                    ]
                    for col in colunas_numericas:
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="coerce")

                    df = df.ffill().bfill()

                    for col in FEATURE_COLUMNS:
                        if col not in df.columns and col != "erro_nivel":
                            df[col] = 0.0

                    if "setpoint_nivel" in df.columns and "nivel" in df.columns:
                        df["erro_nivel"] = np.abs(df["nivel"] - df["setpoint_nivel"])
                    elif "nivel" in df.columns:
                        df["erro_nivel"] = np.abs(df["nivel"] - 250.0)
                    else:
                        df["erro_nivel"] = 0.0

                    bateladas = separar_bateladas_continuas(df)
                    if bateladas:
                        if todas_bateladas:
                            total_pts = sum(len(b) for b in bateladas)
                            print(
                                f"[OK] {len(bateladas)} intervalo(s) encontrado(s) para '{tipo_ensaio}' "
                                f"({total_pts} pontos totais — média será usada como referência)."
                            )
                            return bateladas
                        else:
                            ultima = bateladas[-1]
                            print(f"[OK] {len(ultima)} pontos reais carregados para '{tipo_ensaio}' (última batelada contínua).")
                            return [ultima]

            print(f"[INFO] Resposta HTTP 200 recebida, mas sem dados válidos para '{tipo_ensaio}'.")
        else:
            print(f"[INFO] Sem dados reais para '{tipo_ensaio}' (HTTP {response.status_code}).")
    except Exception as e:
        print(f"[AVISO] Não foi possível conectar ao InfluxDB ({e}). Utilizando gerador sintético para testes.")

    return [gerar_dados_sinteticos(tipo_ensaio)]


def gerar_dados_sinteticos(tipo_ensaio="padrao", pontos=615):
    """
    Gera séries temporais sintéticas de ~615s (15s de regime transitório + 600s de permanente).
    """
    timestamps = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=pontos, freq="1s")
    t = np.linspace(0, pontos, pontos)
    setpoint = 250.0

    if tipo_ensaio == "padrao":
        rpm_base = 1850.0 + 15.0 * np.sin(t / 20.0) + np.random.normal(0, 5, pontos)
        pressao_base = 1.25 + 0.02 * np.sin(t / 15.0) + np.random.normal(0, 0.005, pontos)
        nivel_base = setpoint * (1 - np.exp(-t / 4.0) * np.cos(t / 3.0)) + np.random.normal(0, 0.5, pontos)
        nivel_base[t > 15] = setpoint + np.random.normal(0, 0.8, np.sum(t > 15))
        temp_base = 23.5 + 0.001 * t + np.random.normal(0, 0.05, pontos)
        ts_val = 14.0
    else:
        rpm_base = 2380.0 + 35.0 * np.sin(t / 10.0) + np.random.normal(0, 10, pontos)
        pressao_base = 0.98 + 0.03 * np.cos(t / 12.0) + np.random.normal(0, 0.008, pontos)
        nivel_base = setpoint * (1 - np.exp(-t / 8.0) * np.cos(t / 2.0)) + np.random.normal(0, 1.2, pontos)
        nivel_base[t > 30] = setpoint + np.random.normal(0, 1.1, np.sum(t > 30))
        temp_base = 24.2 + 0.002 * t + np.random.normal(0, 0.05, pontos)
        ts_val = 28.5

    df = pd.DataFrame({
        "_time": timestamps,
        "nivel": nivel_base,
        "setpoint_nivel": setpoint,
        "pressao_pn2594": pressao_base,
        "velocidade_real": rpm_base,
        "velocidade_comandada": rpm_base * 1.01,
        "temperatura": temp_base,
        "tempo_estabilizacao": ts_val,
        "tipo_ensaio": tipo_ensaio,
    })
    df["erro_nivel"] = np.abs(df["nivel"] - df["setpoint_nivel"])
    return df


# ==============================================================================
# 3. MOTOR DE MACHINE LEARNING (ISOLATION FOREST)
# ==============================================================================
def treinar_e_avaliar_ml(df_padrao, df_atual):
    """
    Treina o modelo Isolation Forest sobre todos os dados padrão consolidados
    e avalia a batelada atual ponto a ponto.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_padrao[FEATURE_COLUMNS])
    X_test = scaler.transform(df_atual[FEATURE_COLUMNS])

    model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
    model.fit(X_train)

    predicoes = model.predict(X_test)
    scores = model.score_samples(X_test)

    pontos_anomalos = int(np.sum(predicoes == -1))
    total_pontos = len(predicoes)
    pct_anomalia = (pontos_anomalos / total_pontos) * 100.0 if total_pontos > 0 else 0.0
    score_medio = float(np.mean(scores))

    if pct_anomalia >= 25.0:
        status = "CRÍTICO — ANOMALIA DETECTADA VIA MACHINE LEARNING"
        severidade = "ALTA"
    elif pct_anomalia >= 5.0:
        status = "ATENÇÃO — DESVIO OPERACIONAL DETECTADO VIA ML"
        severidade = "MEDIA"
    else:
        status = "NOMINAL — COMPORTAMENTO RECONHECIDO PELO MODELO"
        severidade = "NORMAL"

    return {
        "model": model,
        "scaler": scaler,
        "predicoes": predicoes,
        "scores": scores,
        "pontos_anomalos": pontos_anomalos,
        "total_pontos": total_pontos,
        "pct_anomalia": pct_anomalia,
        "score_medio": score_medio,
        "status": status,
        "severidade": severidade,
    }


# ==============================================================================
# 4. EXTRAÇÃO DE INDICADORES HIDRÁULICOS E DE CONTROLE
# ==============================================================================
def safe_pct_diff(val_atual, val_padrao):
    if val_padrao == 0 or np.isnan(val_padrao):
        return 0.0
    return ((val_atual - val_padrao) / val_padrao) * 100.0


def calcular_indicadores_hidraulicos(df):
    """
    Extrai as características de uma única batelada contínua e suas métricas físicas/de controle.
    """
    if df.empty or "_time" not in df.columns:
        return {}

    t_seg = (df["_time"] - df["_time"].iloc[0]).dt.total_seconds().to_numpy()
    duracao = float(t_seg[-1]) if len(t_seg) > 0 else 0.0
    total_amostras = len(df)
    freq_hz = (total_amostras / duracao) if duracao > 0 else 1.0

    rpm_medio = float(df["velocidade_real"].mean())
    rpm_pico = float(df["velocidade_real"].max())
    rpm_min = float(df["velocidade_real"].min())
    rpm_std = float(df["velocidade_real"].std()) if total_amostras > 1 else 0.0
    esforco_acumulado = float(trapz_fn(df["velocidade_real"], x=t_seg))

    pressao_media = float(df["pressao_pn2594"].mean())
    pressao_min = float(df["pressao_pn2594"].min())
    pressao_max = float(df["pressao_pn2594"].max())

    setpoint = float(df["setpoint_nivel"].iloc[-1]) if "setpoint_nivel" in df.columns else 250.0
    nivel_medio = float(df["nivel"].mean())
    erro_abs = np.abs(df["nivel"] - setpoint)
    erro_medio = float(erro_abs.mean())
    iae = float(trapz_fn(erro_abs, x=t_seg))

    ts = float(df["tempo_estabilizacao"].max()) if "tempo_estabilizacao" in df.columns else 0.0
    temp_media = float(df["temperatura"].mean()) if "temperatura" in df.columns else 0.0

    return {
        "qtd_bateladas": 1,
        "setpoint": setpoint,
        "duracao_segundos": duracao,
        "total_amostras": total_amostras,
        "freq_hz": freq_hz,
        "rpm_medio": rpm_medio,
        "rpm_pico": rpm_pico,
        "rpm_min": rpm_min,
        "rpm_std": rpm_std,
        "esforco_acumulado": esforco_acumulado,
        "pressao_media": pressao_media,
        "pressao_min": pressao_min,
        "pressao_max": pressao_max,
        "nivel_medio": nivel_medio,
        "erro_medio": erro_medio,
        "iae": iae,
        "ts": ts,
        "temp_media": temp_media,
    }


def calcular_indicadores_medios_bateladas(lista_bateladas):
    """
    Calcula os indicadores hidráulicos de cada intervalo padrão encontrado
    e retorna a média de todos os indicadores como referência consolidada.
    """
    indicadores_individuais = [
        calcular_indicadores_hidraulicos(df) for df in lista_bateladas if not df.empty
    ]
    indicadores_individuais = [ind for ind in indicadores_individuais if ind]

    if not indicadores_individuais:
        return {}

    chaves = indicadores_individuais[0].keys()
    media_geral = {
        k: float(np.mean([ind[k] for ind in indicadores_individuais]))
        for k in chaves if k != "qtd_bateladas"
    }
    media_geral["qtd_bateladas"] = len(indicadores_individuais)
    return media_geral


def classificar_metrica(desvio_pct, limiar_atencao=5.0, limiar_critico=15.0):
    abs_d = abs(desvio_pct)
    if abs_d >= limiar_critico:
        return "DESVIO CRÍTICO"
    elif abs_d >= limiar_atencao:
        return "ATENÇÃO"
    return "OK"


# ==============================================================================
# 5. COMPONENTE VISUAL COMPACTO PARA STATUS OPERACIONAL
# ==============================================================================
class StatusBanner(Flowable):
    """Faixa horizontal compacta com o Status Operacional e a Taxa de Anomalia ML."""
    def __init__(self, status, severidade, pct_anomalia, width, colors):
        super().__init__()
        self._width = width
        self._height = 38
        self.status = status
        self.severidade = severidade
        self.pct_anomalia = pct_anomalia
        self.colors = colors

        if severidade == "ALTA":
            self.bar_color = colors["status_critical"]
            self.bg_color = colors["bg_critical"]
        elif severidade == "MEDIA":
            self.bar_color = colors["status_warning"]
            self.bg_color = colors["bg_warning"]
        else:
            self.bar_color = colors["status_normal"]
            self.bg_color = colors["bg_normal"]

    def wrap(self, availWidth, availHeight):
        return self._width, self._height

    def draw(self):
        c = self.canv
        c.saveState()
        c.setFillColor(self.bg_color)
        c.setStrokeColor(self.bar_color)
        c.setLineWidth(0.75)
        c.rect(0, 0, self._width, self._height, fill=1, stroke=1)

        c.setFillColor(self.bar_color)
        c.rect(0, 0, 7, self._height, fill=1, stroke=0)

        c.setFillColor(self.colors["muted"])
        c.setFont("Helvetica-Bold", 7.5)
        c.drawString(16, self._height - 13, "CONDIÇÃO OPERACIONAL (ISOLATION FOREST)")

        c.setFillColor(self.bar_color)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(16, 9, self.status)

        c.setFillColor(self.colors["muted"])
        c.setFont("Helvetica-Bold", 7.5)
        c.drawRightString(self._width - 14, self._height - 13, "TAXA DE ANOMALIA ML (NOMINAL < 5,0%)")

        c.setFillColor(self.colors["dark"])
        c.setFont("Helvetica-Bold", 13)
        c.drawRightString(self._width - 14, 8, f"{self.pct_anomalia:.1f}%")
        c.restoreState()


# ==============================================================================
# 6. GERAÇÃO DO RELATÓRIO PDF (FICHA TÉCNICA ENXUTA)
# ==============================================================================
def gerar_relatorio_pdf(m_p, m_a, ml_res, output_filename=None):
    """
    Gera um relatório técnico enxuto em PDF (1 página), comparando a batelada
    avaliada contra a média consolidada de todos os ensaios padrão.
    """
    now_dt = datetime.now()
    timestamp_str = now_dt.strftime("%Y%m%d_%H%M%S")
    data_hora_fmt = now_dt.strftime("%d/%m/%Y %H:%M:%S")

    if not output_filename:
        output_filename = f"relatorio_diagnostico_automazoom_{timestamp_str}.pdf"

    scratch_pdf_path = os.path.join(SCRATCH_DIR, output_filename)
    out_pdf_path = os.path.join(OUT_DIR, output_filename)
    latest_pdf_path = os.path.join(OUT_DIR, "relatorio_diagnostico_automazoom_latest.pdf")

    d = {
        "rpm_medio": safe_pct_diff(m_a["rpm_medio"], m_p["rpm_medio"]),
        "rpm_pico": safe_pct_diff(m_a["rpm_pico"], m_p["rpm_pico"]),
        "rpm_std": safe_pct_diff(m_a["rpm_std"], m_p["rpm_std"]),
        "esforco_acumulado": safe_pct_diff(m_a["esforco_acumulado"], m_p["esforco_acumulado"]),
        "pressao_media": safe_pct_diff(m_a["pressao_media"], m_p["pressao_media"]),
        "nivel_medio": safe_pct_diff(m_a["nivel_medio"], m_p["nivel_medio"]),
        "erro_medio": safe_pct_diff(m_a["erro_medio"], m_p["erro_medio"]),
        "ts": safe_pct_diff(m_a["ts"], m_p["ts"]),
        "iae": safe_pct_diff(m_a["iae"], m_p["iae"]),
        "temp_media": safe_pct_diff(m_a["temp_media"], m_p["temp_media"]),
    }

    PAGE_SIZE = LETTER
    MARGIN = 42
    PAGE_W, PAGE_H = PAGE_SIZE
    USABLE_W = PAGE_W - 2 * MARGIN

    style_title = ParagraphStyle(
        "DocTitle", fontName="Helvetica-Bold", fontSize=15,
        textColor=COLORS["primary"], leading=18, spaceAfter=2
    )
    style_subtitle = ParagraphStyle(
        "DocSubtitle", fontName="Helvetica", fontSize=8.5,
        textColor=COLORS["muted"], leading=11, spaceAfter=10
    )
    style_section = ParagraphStyle(
        "SectionHeader", fontName="Helvetica-Bold", fontSize=10,
        textColor=COLORS["primary"], leading=13, spaceBefore=12, spaceAfter=5
    )
    style_th = ParagraphStyle(
        "TableHead", fontName="Helvetica-Bold", fontSize=8,
        textColor=COLORS["white"], leading=10
    )
    style_th_center = ParagraphStyle(
        "TableHeadCenter", parent=style_th, alignment=TA_CENTER
    )
    style_th_right = ParagraphStyle(
        "TableHeadRight", parent=style_th, alignment=TA_RIGHT
    )
    style_td = ParagraphStyle(
        "TableCell", fontName="Helvetica", fontSize=8,
        textColor=COLORS["body"], leading=10
    )
    style_td_bold = ParagraphStyle(
        "TableCellBold", fontName="Helvetica-Bold", fontSize=8,
        textColor=COLORS["dark"], leading=10
    )
    style_td_center = ParagraphStyle(
        "TableCellCenter", parent=style_td, alignment=TA_CENTER
    )
    style_td_right = ParagraphStyle(
        "TableCellRight", parent=style_td, alignment=TA_RIGHT
    )

    def draw_page_chrome(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(COLORS["primary"])
        canvas.setLineWidth(1.2)
        canvas.line(MARGIN, PAGE_H - MARGIN + 6, PAGE_W - MARGIN, PAGE_H - MARGIN + 6)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(COLORS["primary"])
        canvas.drawString(MARGIN, PAGE_H - MARGIN + 10, "AUTOMAZOOM — DIAGNÓSTICO DE DESEMPENHO VIA MACHINE LEARNING")
        canvas.setFillColor(COLORS["muted"])
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - MARGIN + 10, f"EMISSÃO: {data_hora_fmt}")

        y_foot = MARGIN - 16
        canvas.setStrokeColor(COLORS["border"])
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, y_foot + 10, PAGE_W - MARGIN, y_foot + 10)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(COLORS["muted"])
        canvas.drawString(MARGIN, y_foot, f"SENAI Automação Industrial | Org: {INFLUX_ORG} | Bucket: {INFLUX_BUCKET}")
        canvas.drawRightString(PAGE_W - MARGIN, y_foot, f"Página {doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(
        scratch_pdf_path,
        pagesize=PAGE_SIZE,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN + 12, bottomMargin=MARGIN + 6
    )
    frame = Frame(
        doc.leftMargin, doc.bottomMargin,
        USABLE_W, PAGE_H - doc.topMargin - doc.bottomMargin,
        id="main", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0
    )
    doc.addPageTemplates([PageTemplate(id="main_tpl", frames=frame, onPage=draw_page_chrome)])

    story = []

    # 1. TÍTULO DO RELATÓRIO
    story.append(Paragraph("RELATÓRIO TÉCNICO DE DESEMPENHO — BOMBA CENTRÍFUGA", style_title))
    story.append(Paragraph(
        "Bancada Hidráulica Automazoom | Modelo: Isolation Forest (Scikit-Learn) | CLP S7-1215C / IO-Link / Edge IIoT",
        style_subtitle
    ))

    # 2. BANNER DE STATUS OPERACIONAL (ML)
    story.append(StatusBanner(
        ml_res["status"], ml_res["severidade"], ml_res["pct_anomalia"], USABLE_W, COLORS
    ))
    story.append(Spacer(1, 4))

    # 3. SEÇÃO 1: CARACTERÍSTICAS DA AQUISIÇÃO E DO MODELO DE MACHINE LEARNING
    story.append(Paragraph("1. CARACTERÍSTICAS DA AQUISIÇÃO E DO MODELO DE MACHINE LEARNING", style_section))

    qtd_p = int(m_p.get("qtd_bateladas", 1))
    ref_amostras_txt = f"{m_p['total_amostras']:.0f} amostras ({qtd_p} batelada{'s' if qtd_p > 1 else ''})"

    carac_headers = [
        Paragraph("Característica / Parâmetro", style_th),
        Paragraph("Referência (Média)", style_th_center),
        Paragraph("Batelada Avaliada", style_th_center),
        Paragraph("Especificação Técnica", style_th),
    ]
    carac_rows = [
        [
            Paragraph("Duração Média / Total do Ciclo", style_td),
            Paragraph(f"{m_p['duracao_segundos']:.1f} s", style_td_center),
            Paragraph(f"{m_a['duracao_segundos']:.1f} s", style_td_center),
            Paragraph("Regime transitório + regime permanente", style_td),
        ],
        [
            Paragraph("Volume de Registros Coletados", style_td),
            Paragraph(ref_amostras_txt, style_td_center),
            Paragraph(f"{m_a['total_amostras']:.0f} amostras", style_td_center),
            Paragraph("Média histórica consolidada (InfluxDB v2)", style_td),
        ],
        [
            Paragraph("Taxa Efetiva de Amostragem", style_td),
            Paragraph(f"{m_p['freq_hz']:.2f} Hz", style_td_center),
            Paragraph(f"{m_a['freq_hz']:.2f} Hz", style_td_center),
            Paragraph("Aquisição via CLP S7-1215C e Node-RED", style_td),
        ],
        [
            Paragraph("Algoritmo e Padronização", style_td),
            Paragraph("Isolation Forest", style_td_center),
            Paragraph("StandardScaler", style_td_center),
            Paragraph("100 estimadores | contaminação = 2,0%", style_td),
        ],
        [
            Paragraph("Amostras Anômalas / Score Médio", style_td_bold),
            Paragraph("Baseline (0,0%)", style_td_center),
            Paragraph(f"{ml_res['pontos_anomalos']}/{ml_res['total_pontos']} ({ml_res['pct_anomalia']:.1f}%)", style_td_bold),
            Paragraph(f"Score médio de decisão: {ml_res['score_medio']:.4f}", style_td),
        ],
    ]

    t_carac = Table(
        [carac_headers] + carac_rows,
        colWidths=[USABLE_W * 0.28, USABLE_W * 0.20, USABLE_W * 0.18, USABLE_W * 0.34]
    )
    t_carac.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), COLORS["secondary"]),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLORS["white"], COLORS["bg_alt"]]),
        ("GRID", (0, 0), (-1, -1), 0.5, COLORS["border"]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_carac)
    story.append(Spacer(1, 4))

    # 4. SEÇÃO 2: MÉTRICAS HIDRÁULICAS E DE CONTROLE
    story.append(Paragraph("2. MÉTRICAS HIDRÁULICAS E DE DESEMPENHO DE CONTROLE", style_section))

    metricas_spec = [
        ("Rotação Média da Bomba", "RPM", f"{m_p['rpm_medio']:.1f}", f"{m_a['rpm_medio']:.1f}", d["rpm_medio"], 5.0, 15.0),
        ("Rotação de Pico (Máxima)", "RPM", f"{m_p['rpm_pico']:.1f}", f"{m_a['rpm_pico']:.1f}", d["rpm_pico"], 5.0, 15.0),
        ("Desvio Padrão da Rotação", "RPM", f"{m_p['rpm_std']:.2f}", f"{m_a['rpm_std']:.2f}", d["rpm_std"], 15.0, 40.0),
        ("Esforço Acumulado (Integral RPM)", "RPM·s", f"{m_p['esforco_acumulado']:.0f}", f"{m_a['esforco_acumulado']:.0f}", d["esforco_acumulado"], 5.0, 15.0),
        ("Pressão Média de Recalque (PN2594)", "bar", f"{m_p['pressao_media']:.2f}", f"{m_a['pressao_media']:.2f}", d["pressao_media"], 5.0, 15.0),
        ("Faixa de Pressão (Mín – Máx)", "bar", f"{m_p['pressao_min']:.2f} – {m_p['pressao_max']:.2f}", f"{m_a['pressao_min']:.2f} – {m_a['pressao_max']:.2f}", d["pressao_media"], 5.0, 15.0),
        ("Nível Médio no Tanque", "mm", f"{m_p['nivel_medio']:.1f}", f"{m_a['nivel_medio']:.1f}", d["nivel_medio"], 2.0, 5.0),
        ("Tempo de Estabilização (ts)", "s", f"{m_p['ts']:.1f}", f"{m_a['ts']:.1f}", d["ts"], 10.0, 25.0),
        ("Erro Absoluto Acumulado (IAE)", "mm·s", f"{m_p['iae']:.1f}", f"{m_a['iae']:.1f}", d["iae"], 10.0, 25.0),
        ("Temperatura Média do Fluido", "°C", f"{m_p['temp_media']:.1f}", f"{m_a['temp_media']:.1f}", d["temp_media"], 10.0, 20.0),
    ]

    met_headers = [
        Paragraph("Grandeza / Indicador", style_th),
        Paragraph("Unid.", style_th_center),
        Paragraph("Ref. Média", style_th_right),
        Paragraph("Avaliada", style_th_right),
        Paragraph("Desvio (%)", style_th_right),
        Paragraph("Condição", style_th_center),
    ]

    met_rows = []
    for nome, unid, val_p, val_a, dev_val, lim_at, lim_cr in metricas_spec:
        cond = classificar_metrica(dev_val, lim_at, lim_cr)
        met_rows.append([
            Paragraph(nome, style_td_bold if "Rotação Média" in nome or "Esforço" in nome else style_td),
            Paragraph(unid, style_td_center),
            Paragraph(val_p, style_td_right),
            Paragraph(val_a, style_td_bold),
            Paragraph(f"{dev_val:+.1f}%", style_td_right),
            Paragraph(cond, style_td_center),
        ])

    t_met = Table(
        [met_headers] + met_rows,
        colWidths=[
            USABLE_W * 0.34,
            USABLE_W * 0.09,
            USABLE_W * 0.14,
            USABLE_W * 0.14,
            USABLE_W * 0.13,
            USABLE_W * 0.16,
        ]
    )

    met_style = [
        ("BACKGROUND", (0, 0), (-1, 0), COLORS["primary"]),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLORS["white"], COLORS["bg_alt"]]),
        ("GRID", (0, 0), (-1, -1), 0.5, COLORS["border"]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]

    for idx, (_, _, _, _, dev_val, lim_at, lim_cr) in enumerate(metricas_spec, start=1):
        cond = classificar_metrica(dev_val, lim_at, lim_cr)
        if cond == "DESVIO CRÍTICO":
            met_style.append(("TEXTCOLOR", (5, idx), (5, idx), COLORS["status_critical"]))
            met_style.append(("BACKGROUND", (5, idx), (5, idx), COLORS["bg_critical"]))
        elif cond == "ATENÇÃO":
            met_style.append(("TEXTCOLOR", (5, idx), (5, idx), COLORS["status_warning"]))
            met_style.append(("BACKGROUND", (5, idx), (5, idx), COLORS["bg_warning"]))
        else:
            met_style.append(("TEXTCOLOR", (5, idx), (5, idx), COLORS["status_normal"]))

    t_met.setStyle(TableStyle(met_style))
    story.append(t_met)
    story.append(Spacer(1, 4))

    # 5. SEÇÃO 3: VETOR DE CARACTERÍSTICAS MONITORADO PELO ISOLATION FOREST
    story.append(Paragraph("3. VETOR DE CARACTERÍSTICAS MONITORADO PELO ISOLATION FOREST", style_section))

    vec_headers = [
        Paragraph("Variável de Entrada (Feature)", style_th),
        Paragraph("Origem / Sensor", style_th_center),
        Paragraph("Desvio Médio (%)", style_th_right),
        Paragraph("Função na Assinatura Multivariada", style_th),
    ]
    vec_rows = [
        [
            Paragraph("velocidade_real", style_td_bold),
            Paragraph("SINAMICS G120 (RPM)", style_td_center),
            Paragraph(f"{d['rpm_medio']:+.1f}%", style_td_right),
            Paragraph("Esforço de rotação exigido pela malha PID", style_td),
        ],
        [
            Paragraph("pressao_pn2594", style_td_bold),
            Paragraph("Sensor IO-Link (bar)", style_td_center),
            Paragraph(f"{d['pressao_media']:+.1f}%", style_td_right),
            Paragraph("Carga hidráulica na tubulação de recalque", style_td),
        ],
        [
            Paragraph("nivel", style_td_bold),
            Paragraph("Sensor LT3023 (mm)", style_td_center),
            Paragraph(f"{d['nivel_medio']:+.1f}%", style_td_right),
            Paragraph("Variável controlada do tanque de processo", style_td),
        ],
        [
            Paragraph("erro_nivel", style_td_bold),
            Paragraph("|Nível - Setpoint| (mm)", style_td_center),
            Paragraph(f"{d['erro_medio']:+.1f}%", style_td_right),
            Paragraph("Desvio instantâneo de rastreamento do PID", style_td),
        ],
    ]

    t_vec = Table(
        [vec_headers] + vec_rows,
        colWidths=[USABLE_W * 0.24, USABLE_W * 0.22, USABLE_W * 0.16, USABLE_W * 0.38]
    )
    t_vec.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), COLORS["secondary"]),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLORS["white"], COLORS["bg_alt"]]),
        ("GRID", (0, 0), (-1, -1), 0.5, COLORS["border"]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_vec)

    doc.build(story)

    shutil.copy(scratch_pdf_path, out_pdf_path)
    shutil.copy(scratch_pdf_path, latest_pdf_path)

    print(f"[SUCESSO] Relatório PDF gerado com êxito em:\n  - {out_pdf_path}\n  - {latest_pdf_path}")
    return out_pdf_path


# ==============================================================================
# 7. PONTO DE ENTRADA (CLI)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Gerador de Relatório Diagnóstico via Machine Learning (Automazoom)")
    parser.add_argument("--padrao", type=str, default="padrao", help="Tag da batelada padrão de treinamento")
    parser.add_argument("--atual", type=str, default="perturbacao", help="Tag da batelada de teste a ser avaliada")
    parser.add_argument("--output", type=str, default=None, help="Nome do arquivo PDF de saída (opcional)")
    args = parser.parse_args()

    print("=================================================================")
    print("  SISTEMA DE DIAGNÓSTICO VIA MACHINE LEARNING (PDF v9)")
    print("=================================================================")

    print(f"[1/4] Coletando todos os intervalos da Batelada Padrão (tag='{args.padrao}')...")
    bateladas_padrao = buscar_dados_influx(tipo_ensaio=args.padrao, todas_bateladas=True)
    df_padrao_treino = pd.concat(bateladas_padrao, ignore_index=True)

    print(f"[2/4] Coletando dados da Batelada Atual (tag='{args.atual}')...")
    bateladas_atual = buscar_dados_influx(tipo_ensaio=args.atual, todas_bateladas=False)
    df_atual = bateladas_atual[-1]

    print("[3/4] Treinando modelo Isolation Forest e extraindo indicadores físicos...")
    ml_res = treinar_e_avaliar_ml(df_padrao_treino, df_atual)
    ind_padrao = calcular_indicadores_medios_bateladas(bateladas_padrao)
    ind_atual = calcular_indicadores_hidraulicos(df_atual)

    print("[4/4] Gerando ficha técnica em PDF...")
    gerar_relatorio_pdf(ind_padrao, ind_atual, ml_res, output_filename=args.output)

    print("\n-----------------------------------------------------------------")
    print(f" RESULTADO ML: {ml_res['status']}")
    print(f" PONTOS ANÔMALOS DETECTADOS: {ml_res['pct_anomalia']:.1f}% ({ml_res['pontos_anomalos']}/{ml_res['total_pontos']})")
    print(f" SCORE MÉDIO DE DECISÃO: {ml_res['score_medio']:.4f}")
    print("-----------------------------------------------------------------\n")


if __name__ == "__main__":
    main()