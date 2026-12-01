#!/usr/bin/env python3
"""
SISTEMA AUTOMATIZADO DE MONITORAMENTO E RELATÓRIO DE DESEMPENHO HIDRÁULICO - V8.1
===================================================================================
Bancada de Ensaios Automazoom — TCC SENAI Automação Industrial

Características da Versão 8.1:
- Análise comparativa determinística baseada em indicadores físicos e de controle PID.
- Layout técnico enxuto em página única (status operacional, características e métricas).
- Suporte Cross-Platform (Windows, Linux, macOS, Docker) com diretórios './scratch' e './out'.
- Consulta ao InfluxDB v2 via Flux com fallback automático para dados sintéticos de teste.
"""

import io
import os
import argparse
import shutil
from datetime import datetime
import requests
import pandas as pd
import numpy as np

# Imports do ReportLab para geração de PDF
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Flowable
)

# ==============================================================================
# 1. CONFIGURAÇÕES DE CAMINHOS E INFLUXDB
# ==============================================================================
if os.path.exists("/workspace/out") and os.path.exists("/workspace/scratch"):
    SCRATCH_DIR = "/workspace/scratch"
    OUT_DIR = "/workspace/out"
else:
    SCRATCH_DIR = os.path.abspath("./scratch")
    OUT_DIR = os.path.abspath("./out")

os.makedirs(SCRATCH_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

INFLUX_URL = os.getenv("INFLUX_URL", "http://influxdb_clp:8086")
INFLUX_ORG = os.getenv("INFLUX_ORG", "SENAI_TTAUT")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET", "DADOS_AUTOMAZOOM")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "TOKEN_TCC_SENAI_AUTOMACAO")

# Compatibilidade universal para cálculo trapezoidal de integrais (NumPy 1.x e 2.x)
trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))

# Paleta de Cores Industrial (Alto Contraste e Sobriedade)
COLORS = {
    "primary": HexColor("#1A365D"),         # Azul Escuro Institucional
    "secondary": HexColor("#2B6CB0"),       # Azul Técnico
    "dark": HexColor("#1A202C"),            # Quase Preto para Valores Destacados
    "body": HexColor("#2D3748"),            # Cinza Escuro para Texto
    "muted": HexColor("#718096"),           # Cinza Neutro para Legendas/Metadados
    "bg_alt": HexColor("#F7FAFC"),          # Fundo Alternado de Tabela
    "bg_header_box": HexColor("#EDF2F7"),   # Fundo da Linha Totalizadora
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
# 2. SEPARAÇÃO DE BATELADAS E CONSULTA AO INFLUXDB
# ==============================================================================
def isolar_ultima_batelada_continua(df, max_intervalo_segundos=5):
    """
    Extrai a última batelada contínua (Regime Transitório + Permanente),
    detectando pausas maiores que 'max_intervalo_segundos' entre ensaios.
    """
    if df.empty or "_time" not in df.columns:
        return df

    df = df.sort_values("_time").reset_index(drop=True)
    deltas = df["_time"].diff().dt.total_seconds()
    pontos_de_corte = df.index[deltas > max_intervalo_segundos].tolist()

    if pontos_de_corte:
        ultimo_inicio = pontos_de_corte[-1]
        return df.iloc[ultimo_inicio:].reset_index(drop=True)
    return df


def buscar_dados_influx(tipo_ensaio="padrao", horas_atras=24):
    """
    Consulta o InfluxDB v2 via Flux Query.
    Caso esteja offline ou sem registros, aciona o gerador sintético para validação.
    """
    query = f'''
    from(bucket: "{INFLUX_BUCKET}")
      |> range(start: -{horas_atras}h)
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
            df = pd.read_csv(io.StringIO(response.text), comment="#")
            if not df.empty and "_time" in df.columns:
                df["_time"] = pd.to_datetime(df["_time"], format="ISO8601")
                df = df.ffill().bfill()

                if "setpoint_nivel" in df.columns and "nivel" in df.columns:
                    df["erro_nivel"] = np.abs(df["nivel"] - df["setpoint_nivel"])
                elif "nivel" in df.columns:
                    df["erro_nivel"] = np.abs(df["nivel"] - 250.0)

                df_isolado = isolar_ultima_batelada_continua(df)
                print(f"[OK] {len(df_isolado)} registros reais carregados para '{tipo_ensaio}'.")
                return df_isolado
            else:
                print(f"[INFO] Sem registros válidos para '{tipo_ensaio}'.")
        else:
            print(f"[INFO] Sem dados reais para '{tipo_ensaio}' (HTTP {response.status_code}).")
    except Exception as e:
        print(f"[AVISO] Falha na conexão com InfluxDB ({e}). Usando dados sintéticos.")

    return gerar_dados_sinteticos(tipo_ensaio)


def gerar_dados_sinteticos(tipo_ensaio="padrao", pontos=615):
    """
    Gera séries temporais sintéticas de ~615s (15s transitório + 600s permanente).
    """
    timestamps = pd.date_range(end=pd.Timestamp.now(), periods=pontos, freq="1s")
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
# 3. EXTRAÇÃO DE INDICADORES E ANÁLISE COMPARATIVA DE DESEMPENHO
# ==============================================================================
def safe_pct_diff(val_atual, val_padrao):
    if val_padrao == 0 or np.isnan(val_padrao):
        return 0.0
    return ((val_atual - val_padrao) / val_padrao) * 100.0


def calcular_indicadores_hidraulicos(df):
    """
    Extrai as características da batelada e as métricas físicas/de controle.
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
    iae = float(trapz_fn(erro_abs, x=t_seg))

    ts = float(df["tempo_estabilizacao"].max()) if "tempo_estabilizacao" in df.columns else 0.0
    temp_media = float(df["temperatura"].mean()) if "temperatura" in df.columns else 0.0

    return {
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
        "iae": iae,
        "ts": ts,
        "temp_media": temp_media,
    }


def avaliar_desempenho_comparativo(m_p, m_a):
    """
    Calcula os desvios relativos entre a batelada atual e a referência saudável,
    determinando o Índice Global de Divergência (%) por ponderação física.
    """
    desvios = {
        "rpm_medio": safe_pct_diff(m_a["rpm_medio"], m_p["rpm_medio"]),
        "rpm_pico": safe_pct_diff(m_a["rpm_pico"], m_p["rpm_pico"]),
        "rpm_std": safe_pct_diff(m_a["rpm_std"], m_p["rpm_std"]),
        "esforco_acumulado": safe_pct_diff(m_a["esforco_acumulado"], m_p["esforco_acumulado"]),
        "pressao_media": safe_pct_diff(m_a["pressao_media"], m_p["pressao_media"]),
        "nivel_medio": safe_pct_diff(m_a["nivel_medio"], m_p["nivel_medio"]),
        "ts": safe_pct_diff(m_a["ts"], m_p["ts"]),
        "iae": safe_pct_diff(m_a["iae"], m_p["iae"]),
        "temp_media": safe_pct_diff(m_a["temp_media"], m_p["temp_media"]),
    }

    # Ponderação técnica focada na assinatura hidráulica e compensação PID (RPM como indicador principal)
    componentes_indice = [
        ("Rotação Média da Bomba (RPM)", 0.35, desvios["rpm_medio"]),
        ("Esforço Acumulado (Integral RPM)", 0.25, desvios["esforco_acumulado"]),
        ("Pressão Média de Recalque", 0.20, desvios["pressao_media"]),
        ("Tempo de Estabilização (ts)", 0.10, desvios["ts"]),
        ("Erro Acumulado de Nível (IAE)", 0.10, desvios["iae"]),
    ]

    composicao = []
    divergencia_global = 0.0
    for nome, peso, desvio_pct in componentes_indice:
        contribuicao = abs(desvio_pct) * peso
        divergencia_global += contribuicao
        composicao.append({
            "indicador": nome,
            "peso_pct": peso * 100.0,
            "desvio_pct": desvio_pct,
            "contribuicao_pct": contribuicao,
        })

    if divergencia_global >= 20.0:
        status = "CRÍTICO — DESVIO SEVERO DE DESEMPENHO"
        severidade = "ALTA"
    elif divergencia_global >= 5.0:
        status = "ATENÇÃO — VARIAÇÃO OPERACIONAL MODERADA"
        severidade = "MEDIA"
    else:
        status = "NOMINAL — OPERAÇÃO DENTRO DO PADRÃO"
        severidade = "NORMAL"

    return {
        "desvios": desvios,
        "composicao": composicao,
        "divergencia_global": divergencia_global,
        "status": status,
        "severidade": severidade,
    }


def classificar_metrica(desvio_pct, limiar_atencao=5.0, limiar_critico=15.0):
    abs_d = abs(desvio_pct)
    if abs_d >= limiar_critico:
        return "DESVIO CRÍTICO"
    elif abs_d >= limiar_atencao:
        return "ATENÇÃO"
    return "OK"


# ==============================================================================
# 4. COMPONENTE VISUAL COMPACTO PARA STATUS OPERACIONAL
# ==============================================================================
class StatusBanner(Flowable):
    """Faixa horizontal compacta com o Status Operacional e o Índice de Divergência."""
    def __init__(self, status, severidade, divergencia_global, width, colors):
        super().__init__()
        self._width = width
        self._height = 38
        self.status = status
        self.severidade = severidade
        self.divergencia = divergencia_global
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
        # Fundo e borda
        c.setFillColor(self.bg_color)
        c.setStrokeColor(self.bar_color)
        c.setLineWidth(0.75)
        c.rect(0, 0, self._width, self._height, fill=1, stroke=1)

        # Barra lateral indicadora
        c.setFillColor(self.bar_color)
        c.rect(0, 0, 7, self._height, fill=1, stroke=0)

        # Texto esquerdo (Status)
        c.setFillColor(self.colors["muted"])
        c.setFont("Helvetica-Bold", 7.5)
        c.drawString(16, self._height - 13, "CONDIÇÃO OPERACIONAL DA BATELADA")

        c.setFillColor(self.bar_color)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(16, 9, self.status)

        # Texto direito (Índice numérico)
        c.setFillColor(self.colors["muted"])
        c.setFont("Helvetica-Bold", 7.5)
        c.drawRightString(self._width - 14, self._height - 13, "DIVERGÊNCIA GLOBAL (NOMINAL < 5,0%)")

        c.setFillColor(self.colors["dark"])
        c.setFont("Helvetica-Bold", 13)
        c.drawRightString(self._width - 14, 8, f"{self.divergencia:.1f}%")
        c.restoreState()


# ==============================================================================
# 5. GERAÇÃO DO RELATÓRIO PDF (FICHA TÉCNICA DE MÉTRICAS)
# ==============================================================================
def gerar_relatorio_pdf(m_p, m_a, aval, output_filename=None):
    """
    Gera um relatório técnico enxuto em PDF (1 página), focado exclusivamente
    nas características do ensaio e nas métricas físicas de desempenho.
    """
    now_dt = datetime.now()
    timestamp_str = now_dt.strftime("%Y%m%d_%H%M%S")
    data_hora_fmt = now_dt.strftime("%d/%m/%Y %H:%M:%S")

    if not output_filename:
        output_filename = f"relatorio_desempenho_automazoom_{timestamp_str}.pdf"

    scratch_pdf_path = os.path.join(SCRATCH_DIR, output_filename)
    out_pdf_path = os.path.join(OUT_DIR, output_filename)
    latest_pdf_path = os.path.join(OUT_DIR, "relatorio_desempenho_automazoom_latest.pdf")

    PAGE_SIZE = LETTER
    MARGIN = 42
    PAGE_W, PAGE_H = PAGE_SIZE
    USABLE_W = PAGE_W - 2 * MARGIN

    styles = getSampleStyleSheet()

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
        # Cabeçalho superior
        canvas.setStrokeColor(COLORS["primary"])
        canvas.setLineWidth(1.2)
        canvas.line(MARGIN, PAGE_H - MARGIN + 6, PAGE_W - MARGIN, PAGE_H - MARGIN + 6)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(COLORS["primary"])
        canvas.drawString(MARGIN, PAGE_H - MARGIN + 10, "AUTOMAZOOM — MONITORAMENTO E ANÁLISE COMPARATIVA DE DESEMPENHO")
        canvas.setFillColor(COLORS["muted"])
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - MARGIN + 10, f"EMISSÃO: {data_hora_fmt}")

        # Rodapé técnico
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
        "Bancada Hidráulica Automazoom | Controle em Malha Fechada (CLP S7-1215C / IO-Link / Edge IIoT)",
        style_subtitle
    ))

    # 2. BANNER DE STATUS OPERACIONAL
    story.append(StatusBanner(
        aval["status"], aval["severidade"], aval["divergencia_global"], USABLE_W, COLORS
    ))
    story.append(Spacer(1, 4))

    # 3. SEÇÃO 1: CARACTERÍSTICAS DA AQUISIÇÃO E DA BATELADA
    story.append(Paragraph("1. CARACTERÍSTICAS DA AQUISIÇÃO E DO CICLO DE ENSAIO", style_section))

    carac_headers = [
        Paragraph("Característica do Ensaio", style_th),
        Paragraph("Referência (Padrão)", style_th_center),
        Paragraph("Batelada Avaliada", style_th_center),
        Paragraph("Especificação Técnica", style_th),
    ]
    carac_rows = [
        [
            Paragraph("Duração Total do Ciclo", style_td),
            Paragraph(f"{m_p['duracao_segundos']:.1f} s", style_td_center),
            Paragraph(f"{m_a['duracao_segundos']:.1f} s", style_td_center),
            Paragraph("Regime transitório + regime permanente", style_td),
        ],
        [
            Paragraph("Volume de Registros Coletados", style_td),
            Paragraph(f"{m_p['total_amostras']} amostras", style_td_center),
            Paragraph(f"{m_a['total_amostras']} amostras", style_td_center),
            Paragraph("Série temporal contínua (InfluxDB v2)", style_td),
        ],
        [
            Paragraph("Taxa Efetiva de Amostragem", style_td),
            Paragraph(f"{m_p['freq_hz']:.2f} Hz", style_td_center),
            Paragraph(f"{m_a['freq_hz']:.2f} Hz", style_td_center),
            Paragraph("Aquisição via CLP S7-1215C e Node-RED", style_td),
        ],
        [
            Paragraph("Variável Primária de Carga", style_td),
            Paragraph("Rotação (RPM)", style_td_center),
            Paragraph("Rotação (RPM)", style_td_center),
            Paragraph("Indicador de compensação da malha PID", style_td),
        ],
    ]

    t_carac = Table(
        [carac_headers] + carac_rows,
        colWidths=[USABLE_W * 0.28, USABLE_W * 0.19, USABLE_W * 0.19, USABLE_W * 0.34]
    )
    t_carac.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), COLORS["secondary"]),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLORS["white"], COLORS["bg_alt"]]),
        ("GRID", (0, 0), (-1, -1), 0.5, COLORS["border"]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_carac)
    story.append(Spacer(1, 4))

    # 4. SEÇÃO 2: MÉTRICAS HIDRÁULICAS E DE CONTROLE
    story.append(Paragraph("2. MÉTRICAS HIDRÁULICAS E DE DESEMPENHO DE CONTROLE", style_section))

    d = aval["desvios"]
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
        Paragraph("Referência", style_th_right),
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
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]

    # Destaque colorido sutil na coluna de condição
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

    # 5. SEÇÃO 3: COMPOSIÇÃO DO ÍNDICE DE DIVERGÊNCIA
    story.append(Paragraph("3. COMPOSIÇÃO DO ÍNDICE GLOBAL DE DIVERGÊNCIA", style_section))

    comp_headers = [
        Paragraph("Indicador Ponderado", style_th),
        Paragraph("Peso (%)", style_th_center),
        Paragraph("Desvio Relativo (%)", style_th_right),
        Paragraph("Contribuição no Índice (%)", style_th_right),
    ]
    comp_rows = []
    for item in aval["composicao"]:
        comp_rows.append([
            Paragraph(item["indicador"], style_td),
            Paragraph(f"{item['peso_pct']:.0f}%", style_td_center),
            Paragraph(f"{item['desvio_pct']:+.1f}%", style_td_right),
            Paragraph(f"{item['contribuicao_pct']:.2f}%", style_td_right),
        ])
    comp_rows.append([
        Paragraph("ÍNDICE GLOBAL DE DIVERGÊNCIA CALCULADO", style_td_bold),
        Paragraph("100%", style_td_center),
        Paragraph("—", style_td_right),
        Paragraph(f"{aval['divergencia_global']:.2f}%", style_td_bold),
    ])

    t_comp = Table(
        [comp_headers] + comp_rows,
        colWidths=[USABLE_W * 0.44, USABLE_W * 0.14, USABLE_W * 0.20, USABLE_W * 0.22]
    )
    t_comp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), COLORS["secondary"]),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [COLORS["white"], COLORS["bg_alt"]]),
        ("BACKGROUND", (0, -1), (-1, -1), COLORS["bg_header_box"]),
        ("GRID", (0, 0), (-1, -1), 0.5, COLORS["border"]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_comp)

    doc.build(story)

    shutil.copy(scratch_pdf_path, out_pdf_path)
    shutil.copy(scratch_pdf_path, latest_pdf_path)

    print(f"[SUCESSO] Relatório PDF gerado em:\n  - {out_pdf_path}\n  - {latest_pdf_path}")
    return out_pdf_path


# ==============================================================================
# 6. PONTO DE ENTRADA (CLI)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Gerador de Relatório de Desempenho Hidráulico (Automazoom)")
    parser.add_argument("--padrao", type=str, default="padrao", help="Tag da batelada padrão de referência")
    parser.add_argument("--atual", type=str, default="perturbacao", help="Tag da batelada a ser avaliada")
    parser.add_argument("--output", type=str, default=None, help="Nome do arquivo PDF de saída (opcional)")
    args = parser.parse_args()

    print("=================================================================")
    print("  MONITORAMENTO E RELATÓRIO DE DESEMPENHO HIDRÁULICO (PDF v8.1)")
    print("=================================================================")

    print(f"[1/4] Carregando batelada de referência (tag='{args.padrao}')...")
    df_padrao = buscar_dados_influx(tipo_ensaio=args.padrao)

    print(f"[2/4] Carregando batelada avaliada (tag='{args.atual}')...")
    df_atual = buscar_dados_influx(tipo_ensaio=args.atual)

    print("[3/4] Calculando métricas físicas e análise comparativa...")
    ind_padrao = calcular_indicadores_hidraulicos(df_padrao)
    ind_atual = calcular_indicadores_hidraulicos(df_atual)
    aval = avaliar_desempenho_comparativo(ind_padrao, ind_atual)

    print("[4/4] Gerando ficha técnica em PDF...")
    gerar_relatorio_pdf(ind_padrao, ind_atual, aval, output_filename=args.output)

    print("\n-----------------------------------------------------------------")
    print(f" CONDIÇÃO: {aval['status']}")
    print(f" ÍNDICE GLOBAL DE DIVERGÊNCIA: {aval['divergencia_global']:.2f}%")
    print("-----------------------------------------------------------------\n")


if __name__ == "__main__":
    main()