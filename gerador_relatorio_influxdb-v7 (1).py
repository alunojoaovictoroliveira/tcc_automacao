#!/usr/bin/env python3
"""
SISTEMA DE DIAGNÓSTICO INTELIGENTE VIA MACHINE LEARNING (ISOLATION FOREST) - VERSÃO 7
===================================================================================
Bancada de Ensaios Automazoom — TCC SENAI Automação Industrial

Novidades e Correções da Versão 7:
- Suporte Cross-Platform (Windows, Linux, macOS, Docker): Detecção e criação automática
  de diretórios locais ('./scratch' e './out') caso os caminhos '/workspace/' não existam.
- Correção do erro de FileNotFoundError ao executar localmente no Windows.
- Aumento do Timeout HTTP para 15 segundos na consulta ao InfluxDB para evitar 'Read timed out'.
- Geração de relatório em PDF de alta legibilidade industrial via ReportLab.
- Proteção e salvamento seguro sem sobrescrever scripts Python.
"""

import sys
import io
import os
import argparse
import shutil
from datetime import datetime
import requests
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Imports do ReportLab para geração de PDF
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Flowable
)

# ==============================================================================
# 1. CONFIGURAÇÕES DE CAMINHOS E INFLUXDB
# ==============================================================================
# Detecção Inteligente de Diretórios para Execução Cross-Platform (Windows/Linux/Docker)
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

# Variáveis para o modelo de Machine Learning (Vetor de Características)
FEATURE_COLUMNS = ["velocidade_real", "pressao_pn2594", "nivel", "erro_nivel"]

# Compatibilidade universal para cálculo trapezoidal de integrais (NumPy 1.x e 2.x)
trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

# Paleta de Cores Profissional para PDF (Legibilidade Industrial)
COLORS = {
    'primary': HexColor('#1A365D'),      # Azul Escuro Corporativo / SENAI
    'secondary': HexColor('#2B6CB0'),    # Azul Médio para Cabeçalhos
    'body': HexColor('#2D3748'),         # Cinza Escuro para Texto Principal
    'muted': HexColor('#718096'),        # Cinza Neutro para Legendas
    'bg_alt': HexColor('#F7FAFC'),       # Fundo Leve para Tabela
    'border': HexColor('#E2E8F0'),       # Linhas de Bordas
    'white': HexColor('#FFFFFF'),
    'status_normal': HexColor('#2F855A'),   # Verde para Estado Nominal
    'status_warning': HexColor('#DD6B20'),  # Laranja para Atenção
    'status_critical': HexColor('#C53030'), # Vermelho para Alerta Crítico
    'bg_normal': HexColor('#F0FFF4'),
    'bg_warning': HexColor('#FFFAF0'),
    'bg_critical': HexColor('#FFF5F5')
}


# ==============================================================================
# 2. SEPARAÇÃO DINÂMICA DE BATELADAS E CONSULTA AO INFLUXDB
# ==============================================================================
def isolar_ultima_batelada_continua(df, max_intervalo_segundos=5):
    """
    Identifica e extrai a última batelada completa (Regime Transitório + Permanente),
    detectando a pausa entre ensaios sem cortar os primeiros segundos do processo.
    """
    if df.empty or "_time" not in df.columns:
        return df

    df = df.sort_values("_time").reset_index(drop=True)
    deltas = df["_time"].diff().dt.total_seconds()

    pontos_de_corte = df.index[deltas > max_intervalo_segundos].tolist()

    if pontos_de_corte:
        ultimo_inicio = pontos_de_corte[-1]
        df_ultima_batelada = df.iloc[ultimo_inicio:].reset_index(drop=True)
    else:
        df_ultima_batelada = df

    return df_ultima_batelada


def buscar_dados_influx(tipo_ensaio="padrao", horas_atras=240):
    """
    Consulta o InfluxDB v2 via Flux Query com timeout expandido para 15s.
    Se o InfluxDB estiver offline ou sem registros, aciona o gerador sintético.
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
        "Accept": "application/csv"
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
                print(f"[OK] {len(df_isolado)} pontos reais carregados para '{tipo_ensaio}' (última batelada contínua).")
                return df_isolado
            else:
                print(f"[INFO] Resposta HTTP 200 recebida, mas sem dados válidos para '{tipo_ensaio}'.")
        else:
            print(f"[INFO] Sem dados reais para '{tipo_ensaio}' (HTTP {response.status_code}).")
    except Exception as e:
        print(f"[AVISO] Não foi possível conectar ao InfluxDB ({e}). Utilizando gerador sintético para testes.")

    return gerar_dados_sinteticos(tipo_ensaio)


def gerar_dados_sinteticos(tipo_ensaio="padrao", pontos=615):
    """
    Gera dados sintéticos de ~615s (15s de regime transitório + 600s de permanente).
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
        "tipo_ensaio": tipo_ensaio
    })
    df["erro_nivel"] = np.abs(df["nivel"] - df["setpoint_nivel"])
    return df


# ==============================================================================
# 3. MOTOR DE MACHINE LEARNING (ISOLATION FOREST)
# ==============================================================================
def treinar_e_avaliar_ml(df_padrao, df_atual):
    """
    Treina o modelo Isolation Forest no baseline e avalia a batelada de teste.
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
        status = "ALERTA CRITICO: ANOMALIA DETECTADA VIA MACHINE LEARNING"
        severidade = "ALTA"
        parecer = (
            f"O modelo de Machine Learning (Isolation Forest) classificou {pct_anomalia:.1f}% "
            f"dos pontos temporais da batelada como anomalo ({pontos_anomalos}/{total_pontos} amostras). "
            "Foi identificado um desvio estatistico severo na assinatura hidraulica do processo "
            "em relacao a batelada padrao de referencia."
        )
    elif pct_anomalia >= 5.0:
        status = "ATENCAO: DESVIO OPERACIONAL DETECTADO VIA MACHINE LEARNING"
        severidade = "MEDIA"
        parecer = (
            f"O algoritmo de ML detectou {pct_anomalia:.1f}% de amostras fora do padrao de treinamento. "
            "Existe uma perturbacao moderada afetando o comportamento nominal do sistema."
        )
    else:
        status = "NOMINAL: COMPORTAMENTO RECONHECIDO PELO MODELO DE ML"
        severidade = "NORMAL"
        parecer = (
            f"O modelo de ML validou a batelada atual com apenas {pct_anomalia:.1f}% de discrepancia. "
            "O padrao de funcionamento corresponde com alta fidelidade ao baseline de treinamento."
        )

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
        "parecer": parecer
    }


# ==============================================================================
# 4. EXTRAÇÃO DE INDICADORES HIDRÁULICOS
# ==============================================================================
def safe_pct_diff(val_atual, val_padrao):
    if val_padrao == 0 or np.isnan(val_padrao):
        return 0.0
    return ((val_atual - val_padrao) / val_padrao) * 100.0


def calcular_indicadores_hidraulicos(df):
    if df.empty or "_time" not in df.columns:
        return {}

    t_seg = (df["_time"] - df["_time"].iloc[0]).dt.total_seconds().to_numpy()

    rpm_medio = float(df["velocidade_real"].mean())
    rpm_pico = float(df["velocidade_real"].max())
    esforco_acumulado = float(trapz_fn(df["velocidade_real"], x=t_seg))
    pressao_media = float(df["pressao_pn2594"].mean())
    
    setpoint = df["setpoint_nivel"].iloc[-1] if "setpoint_nivel" in df.columns else 250.0
    erro_abs = np.abs(df["nivel"] - setpoint)
    iae = float(trapz_fn(erro_abs, x=t_seg))
    
    ts = float(df["tempo_estabilizacao"].max()) if "tempo_estabilizacao" in df.columns else 0.0
    temp_media = float(df["temperatura"].mean())

    return {
        "rpm_medio": rpm_medio,
        "rpm_pico": rpm_pico,
        "esforco_acumulado": esforco_acumulado,
        "pressao_media": pressao_media,
        "iae": iae,
        "ts": ts,
        "temp_media": temp_media,
        "duracao_segundos": float(t_seg[-1]) if len(t_seg) > 0 else 0.0,
        "total_amostras": len(df)
    }


# ==============================================================================
# 5. GERADOR DE COMPONENTES VISUAIS PARA REPORTLAB
# ==============================================================================
class CalloutStatusPanel(Flowable):
    """Painel destacado para exibir o Status do Diagnóstico e Severidade sem emojis."""
    def __init__(self, status, severidade, parecer, width, colors, body_style):
        Flowable.__init__(self)
        self._width = width
        self.colors = colors
        self.status = status
        self.severidade = severidade
        
        if severidade == "ALTA":
            self.bar_color = colors['status_critical']
            self.bg_color = colors['bg_critical']
        elif severidade == "MEDIA":
            self.bar_color = colors['status_warning']
            self.bg_color = colors['bg_warning']
        else:
            self.bar_color = colors['status_normal']
            self.bg_color = colors['bg_normal']
            
        self.bar_w = 8
        self.pad = 12
        inner_w = self._width - self.bar_w - 2 * self.pad
        
        text_content = f"<b>DIAGNOSTICO:</b> {status}<br/><b>SEVERIDADE:</b> {severidade}<br/><br/><b>Parecer Tecnico:</b> {parecer}"
        self._para = Paragraph(text_content, body_style)
        self._para_w, self._para_h = self._para.wrap(inner_w, 10000)
        self._height = self._para_h + 2 * self.pad

    def wrap(self, availWidth, availHeight):
        return self._width, self._height

    def draw(self):
        self.canv.setFillColor(self.bg_color)
        self.canv.rect(0, 0, self._width, self._height, fill=1, stroke=0)
        self.canv.setFillColor(self.bar_color)
        self.canv.rect(0, 0, self.bar_w, self._height, fill=1, stroke=0)
        self._para.drawOn(self.canv, self.bar_w + self.pad, self.pad)


# ==============================================================================
# 6. GERAÇÃO DO RELATÓRIO PDF FORMATAÇÃO PROFISSIONAL
# ==============================================================================
def gerar_relatorio_pdf(m_p, m_a, ml_res, output_filename=None):
    """
    Gera um documento PDF de alta legibilidade, sem emojis, focado no rigor técnico.
    """
    now_dt = datetime.now()
    timestamp_str = now_dt.strftime("%Y%m%d_%H%M%S")
    data_hora_fmt = now_dt.strftime("%d/%m/%Y %H:%M:%S")

    if not output_filename:
        output_filename = f"relatorio_diagnostico_automazoom_{timestamp_str}.pdf"

    scratch_pdf_path = os.path.join(SCRATCH_DIR, output_filename)
    out_pdf_path = os.path.join(OUT_DIR, output_filename)
    latest_pdf_path = os.path.join(OUT_DIR, "relatorio_diagnostico_automazoom_latest.pdf")

    # Variações percentuais
    dev_rpm = safe_pct_diff(m_a["rpm_medio"], m_p["rpm_medio"])
    dev_pressao = safe_pct_diff(m_a["pressao_media"], m_p["pressao_media"])
    dev_ts = safe_pct_diff(m_a["ts"], m_p["ts"])
    dev_esforco = safe_pct_diff(m_a["esforco_acumulado"], m_p["esforco_acumulado"])
    dev_iae = safe_pct_diff(m_a["iae"], m_p["iae"])
    dev_temp = safe_pct_diff(m_a["temp_media"], m_p["temp_media"])

    PAGE_SIZE = LETTER
    MARGIN = 54  # 0.75 polegada
    PAGE_W, PAGE_H = PAGE_SIZE
    USABLE_W = PAGE_W - 2 * MARGIN

    styles = getSampleStyleSheet()
    
    style_title = ParagraphStyle(
        'DocTitle', fontName='Helvetica-Bold', fontSize=20,
        textColor=COLORS['primary'], leading=24, spaceAfter=4
    )
    style_subtitle = ParagraphStyle(
        'DocSubtitle', fontName='Helvetica', fontSize=10,
        textColor=COLORS['muted'], leading=14, spaceAfter=14
    )
    style_h1 = ParagraphStyle(
        'H1', fontName='Helvetica-Bold', fontSize=13,
        textColor=COLORS['primary'], leading=17, spaceBefore=14, spaceAfter=8
    )
    style_body = ParagraphStyle(
        'Body', fontName='Helvetica', fontSize=9.5,
        textColor=COLORS['body'], leading=14, spaceAfter=6
    )
    style_table_head = ParagraphStyle(
        'TableHead', fontName='Helvetica-Bold', fontSize=9,
        textColor=COLORS['white'], leading=12
    )
    style_table_body = ParagraphStyle(
        'TableBody', fontName='Helvetica', fontSize=8.5,
        textColor=COLORS['body'], leading=11
    )
    style_callout = ParagraphStyle(
        'CalloutText', fontName='Helvetica', fontSize=9.5,
        textColor=COLORS['body'], leading=14
    )

    def draw_page_decorations(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(COLORS['primary'])
        canvas.setLineWidth(1)
        canvas.line(MARGIN, PAGE_H - MARGIN + 8, PAGE_W - MARGIN, PAGE_H - MARGIN + 8)
        
        canvas.setFont('Helvetica-Bold', 8)
        canvas.setFillColor(COLORS['muted'])
        canvas.drawString(MARGIN, PAGE_H - MARGIN + 12, "AUTOMAZOOM — SISTEMA DE DIAGNÓSTICO DE PROCESSO VIA IA")
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - MARGIN + 12, data_hora_fmt)

        y_footer = MARGIN - 20
        canvas.setStrokeColor(COLORS['border'])
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, y_footer + 12, PAGE_W - MARGIN, y_footer + 12)
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(COLORS['muted'])
        canvas.drawString(MARGIN, y_footer, "SENAI Automação Industrial — Módulo de Análise e Relatórios (Python)")
        canvas.drawRightString(PAGE_W - MARGIN, y_footer, f"Página {doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(
        scratch_pdf_path,
        pagesize=PAGE_SIZE,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN + 18, bottomMargin=MARGIN + 10
    )

    content_frame = Frame(
        doc.leftMargin, doc.bottomMargin,
        USABLE_W, PAGE_H - doc.topMargin - doc.bottomMargin,
        id='main'
    )

    doc.addPageTemplates([
        PageTemplate(id='content', frames=content_frame, onPage=draw_page_decorations)
    ])

    story = []

    # 1. TÍTULO E CABEÇALHO DO DOCUMENTO
    story.append(Paragraph("RELATORIO DE DIAGNOSTICO E DESEMPENHO HIDRAULICO", style_title))
    story.append(Paragraph(
        f"<b>Bancada de Ensaios Automazoom</b> | Modelo: Isolation Forest (Scikit-Learn) | "
        f"Data: {data_hora_fmt}<br/>"
        f"Organizacao: <code>{INFLUX_ORG}</code> | Bucket: <code>{INFLUX_BUCKET}</code>",
        style_subtitle
    ))

    # 2. SEÇÃO 1: PARECER TÉCNICO E STATUS DA IA
    story.append(Paragraph("1. DIAGNOSTICO EXECUTIVO DA IA", style_h1))
    status_panel = CalloutStatusPanel(
        ml_res['status'], ml_res['severidade'], ml_res['parecer'],
        USABLE_W, COLORS, style_callout
    )
    story.append(status_panel)
    story.append(Spacer(1, 10))

    meta_headers = ["Parametro de Avaliacao ML", "Valor Calculado"]
    meta_rows = [
        ["Taxa de Anomalia Detectada pelo Modelo", f"{ml_res['pct_anomalia']:.1f}% ({ml_res['pontos_anomalos']}/{ml_res['total_pontos']} pontos temporais)"],
        ["Score Medio de Anomalia (Isolation Forest)", f"{ml_res['score_medio']:.4f}"],
        ["Duracao da Batelada Avaliada", f"{m_a['duracao_segundos']:.1f} s ({m_a['total_amostras']} amostras)"],
        ["Variacao do Tempo de Estabilizacao (ts)", f"{m_a['ts']:.1f} s ({dev_ts:+.1f}% vs. baseline)"],
        ["Variacao Media de Esforco (RPM)", f"{m_a['rpm_medio']:.1f} RPM ({dev_rpm:+.1f}% vs. baseline)"]
    ]

    t_meta_header = [Paragraph(f"<b>{h}</b>", style_table_head) for h in meta_headers]
    t_meta_rows = [[Paragraph(str(c), style_table_body) for c in r] for r in meta_rows]
    t_meta = Table([t_meta_header] + t_meta_rows, colWidths=[USABLE_W * 0.45, USABLE_W * 0.55])
    t_meta.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLORS['secondary']),
        ('TEXTCOLOR', (0, 0), (-1, 0), COLORS['white']),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [COLORS['white'], COLORS['bg_alt']]),
        ('GRID', (0, 0), (-1, -1), 0.5, COLORS['border']),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 12))

    # 3. SEÇÃO 2: COMPARATIVO DAS GRANDEZAS FÍSICAS
    story.append(Paragraph("2. COMPARATIVO DAS GRANDEZAS FISICAS (BASELINE VS. ATUAL)", style_h1))
    story.append(Paragraph(
        "A tabela abaixo quantifica as alteracoes operacionais registradas entre a <b>Batelada Padrao de Referencia</b> "
        "e a <b>Batelada Avaliada</b>, fornecendo a fundamentacao hidraulica para o diagnostico emitido.",
        style_body
    ))

    comp_headers = ["Grandeza Medida", "Baseline (Padrao)", "Batelada Avaliada", "Desvio Relativo (%)"]
    comp_rows = [
        ["Tempo de Estabilizacao (ts)", f"{m_p['ts']:.1f} s", f"{m_a['ts']:.1f} s", f"{dev_ts:+.1f}%"],
        ["Rotacao Media da Bomba", f"{m_p['rpm_medio']:.1f} RPM", f"{m_a['rpm_medio']:.1f} RPM", f"{dev_rpm:+.1f}%"],
        ["Esforco Acumulado (Integral RPM)", f"{m_p['esforco_acumulado']:.0f} RPM s", f"{m_a['esforco_acumulado']:.0f} RPM s", f"{dev_esforco:+.1f}%"],
        ["Pressao no Recalque (PN2594)", f"{m_p['pressao_media']:.2f} bar", f"{m_a['pressao_media']:.2f} bar", f"{dev_pressao:+.1f}%"],
        ["Erro Acumulado de Nivel (IAE)", f"{m_p['iae']:.1f} mm s", f"{m_a['iae']:.1f} mm s", f"{dev_iae:+.1f}%"],
        ["Temperatura Media do Fluido", f"{m_p['temp_media']:.1f} C", f"{m_a['temp_media']:.1f} C", f"{dev_temp:+.1f}%"]
    ]

    t_comp_header = [Paragraph(f"<b>{h}</b>", style_table_head) for h in comp_headers]
    t_comp_rows = [[Paragraph(str(c), style_table_body) for c in r] for r in comp_rows]
    w_cols = [USABLE_W * 0.35, USABLE_W * 0.22, USABLE_W * 0.23, USABLE_W * 0.20]
    t_comp = Table([t_comp_header] + t_comp_rows, colWidths=w_cols)
    t_comp.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), COLORS['primary']),
        ('TEXTCOLOR', (0, 0), (-1, 0), COLORS['white']),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [COLORS['white'], COLORS['bg_alt']]),
        ('GRID', (0, 0), (-1, -1), 0.5, COLORS['border']),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(t_comp)
    story.append(Spacer(1, 12))

    # 4. SEÇÃO 3: ARQUITETURA DO MODELO DE MACHINE LEARNING
    story.append(Paragraph("3. FUNDAMENTACAO DO MACHINE LEARNING ADAPTATIVO", style_h1))
    story.append(Paragraph(
        "O sistema utiliza o algoritmo de aprendizado nao supervisionado <b>Isolation Forest</b> (scikit-learn). "
        "A grande vantagem dessa abordagem sobre alarmes convencionais e a <b>independencia de limites estaticos</b>: "
        "o modelo mapeia a distribuicao estatistica conjunta das variaveis dinamicas (RPM, Pressao PN2594, Nivel e Erro de Nivel). "
        "Caso o setpoint de processo ou as caracteristicas hidraulicas da bancada sejam alterados, basta executar uma nova batelada "
        "padrao. O algoritmo se recalibra automaticamente (funcao <code>.fit()</code>) sem necessidade de reprogramacao do codigo.",
        style_body
    ))
    story.append(Spacer(1, 10))

    # 5. SEÇÃO 4: PLANO DE AÇÃO E MANUTENÇÃO PREVENTIVA
    story.append(Paragraph("4. RECOMENDACOES PARA MANUTENCAO E OPERACAO", style_h1))
    
    if ml_res['severidade'] == "ALTA":
        rec_text = (
            "<b>1. Linha de Recalque:</b> Inspecionar urgentemente tubulacao, conexoes e valvula de descarga quanto a vazamentos severos.<br/>"
            "<b>2. Atuador e Inversor:</b> Verificar sobreaquecimento na bomba centrifuga e elevado consumo de corrente no SINAMICS G120.<br/>"
            "<b>3. Instrumentacao IO-Link:</b> Validar a integridade fisica e sinais digitais dos sensores <code>PN2594</code> e <code>LT3023</code>."
        )
    elif ml_res['severidade'] == "MEDIA":
        rec_text = (
            "<b>1. Inspecao Preventiva:</b> Verificar vedações e estabilidade da valvula de perturbacao.<br/>"
            "<b>2. Monitoramento de Tendencia:</b> Acompanhar a curva de estabilizacao (ts) nas proximas bateladas.<br/>"
            "<b>3. Sensor de Pressao:</b> Checar limpeza e calibracao do sensor <code>PN2594</code>."
        )
    else:
        rec_text = (
            "<b>1. Operacao Nominal:</b> Manter a frequencia preventiva regular da bancada didatica.<br/>"
            "<b>2. Manutencao de Baseline:</b> Nenhuma acao corretiva necessaria. O sistema opera em perfeito alinhamento com a referencia."
        )

    story.append(Paragraph(rec_text, style_body))

    doc.build(story)
    
    # Copia o relatório PDF gerado para o diretório final
    shutil.copy(scratch_pdf_path, out_pdf_path)
    shutil.copy(scratch_pdf_path, latest_pdf_path)

    print(f"[SUCESSO] Relatório PDF gerado com êxito em:\n  - {out_pdf_path}\n  - {latest_pdf_path}")
    return out_pdf_path


def main():
    parser = argparse.ArgumentParser(description="Gerador de Relatório Diagnóstico via Machine Learning (Automazoom)")
    parser.add_argument("--padrao", type=str, default="padrao", help="Tag da batelada padrão de treinamento")
    parser.add_argument("--atual", type=str, default="perturbacao", help="Tag da batelada de teste a ser avaliada")
    parser.add_argument("--output", type=str, default=None, help="Nome do arquivo PDF de saída (opcional)")
    
    args = parser.parse_args()

    print("=================================================================")
    print("  INICIANDO SISTEMA DE DIAGNÓSTICO VIA MACHINE LEARNING (PDF v7)")
    print("=================================================================")

    print(f"[1/4] Coletando dados da Batelada Padrão (tag='{args.padrao}')...")
    df_padrao = buscar_dados_influx(tipo_ensaio=args.padrao)

    print(f"[2/4] Coletando dados da Batelada Atual (tag='{args.atual}')...")
    df_atual = buscar_dados_influx(tipo_ensaio=args.atual)

    print("[3/4] Treinando modelo de Machine Learning e avaliando anomalias...")
    ml_res = treinar_e_avaliar_ml(df_padrao, df_atual)
    ind_padrao = calcular_indicadores_hidraulicos(df_padrao)
    ind_atual = calcular_indicadores_hidraulicos(df_atual)

    print("[4/4] Gerando relatório diagnóstico em PDF profissional...")
    pdf_path = gerar_relatorio_pdf(ind_padrao, ind_atual, ml_res, output_filename=args.output)

    print("\n-----------------------------------------------------------------")
    print(f" RESULTADO ML: {ml_res['status']}")
    print(f" PONTOS ANÔMALOS DETECTADOS PELO MODELO: {ml_res['pct_anomalia']:.1f}% ({ml_res['pontos_anomalos']}/{ml_res['total_pontos']})")
    print("-----------------------------------------------------------------\n")

if __name__ == "__main__":
    main()
