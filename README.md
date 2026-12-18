


# Diagnóstico Automático de Imagens Endoscópicas do Trato Gastrointestinal Usando Visão Computacional

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-TCC%20Aprovado-brightgreen)

Repositório oficial do Trabalho de Conclusão de Curso (TCC) apresentado ao curso de **Bacharelado em Sistemas de Informação** da **Universidade Federal do Piauí (UFPI)** — *Campus* Senador Helvídio Nunes de Barros (CSHNB), em Picos-PI.

---

## 📋 Visão Geral

O diagnóstico precoce de patologias gastrointestinais via endoscopia é fundamental para a redução da mortalidade associada a doenças como o câncer colorretal e enfermidades inflamatórias crônicas. Contudo, modelos de Aprendizado Profundo treinados em imagens endoscópicas brutas frequentemente sofrem de **aprendizado por atalho (*shortcut learning*)**, apoiando-se em bordas escuras e marcadores gráficos do equipamento (*Heads-Up Display* — HUD) em vez de analisar a mucosa real.

Este projeto propõe e avalia um *pipeline* completo, automático e explicável para a classificação integral das **8 classes da base pública Kvasir-V2**, combinando:
1. **Pré-processamento espacial:** Extração da Região de Interesse (**ROI**) e supressão de marcações de HUD via ***inpainting* de Telea**;
2. **Seleção sistemática:** Treinamento e avaliação controlada de **17 arquiteturas de CNNs** (6 famílias) com seleção estrita no conjunto de validação;
3. **Aprendizado por Comitê (*Ensemble*):** Combinação dos 5 melhores modelos por votação suave (**Soft Voting**);
4. **Explicabilidade Visual (XAI):** Auditoria qualitativa das decisões por meio de mapas de ativação **Grad-CAM**.

---

## 📁 Estrutura do Repositório

Os experimentos estão organizados em três *notebooks* sequenciais:

| Ordem | Arquivo | Descrição |
| :---: | :--- | :--- |
| **1** | `01_preprocessamento_roi_telea.ipynb` | Aplica o recorte da Região de Interesse (ROI) para remoção de bordas pretas e o algoritmo de *inpainting* de Telea sobre a máscara HSV do quadro verde (*ScopeGuide*/HUD) em todas as 8.000 imagens da base Kvasir-V2. |
| **2** | `02_treinamento_e_ensemble_kvasir_v2.ipynb` | Executa o particionamento estratificado (80/10/10), o treinamento via *Transfer Learning* das 17 arquiteturas (PyTorch/Torchvision + Ultralytics YOLOv8), o ranqueamento individual na validação, as matrizes de confusão do Top 5 e a avaliação final dos comitês (*Soft* e *Hard Voting*) no conjunto de teste. |
| **3** | `03_auditoria_gradcam_xai.ipynb` | Carrega os pesos salvos do *Ensemble* Top 5 e gera os 800 painéis comparativos de interpretabilidade visual (**Grad-CAM**) sobre o conjunto de teste isolado, utilizando processamento em micro-lotes para controle de VRAM. |

---

## 🗂️ Base de Dados (Kvasir-V2)

Os experimentos utilizam a base pública **[Kvasir-V2](https://datasets.simula.no/kvasir/)**, composta por **8.000 imagens endoscópicas** balanceadas (1.000 por categoria), distribuídas em 8 classes:

* **Marcos Anatômicos:** `normal-z-line`, `normal-pylorus`, `normal-cecum`
* **Achados Patológicos:** `esophagitis`, `polyps`, `ulcerative-colitis`
* **Procedimentos de Remoção de Pólipos:** `dyed-lifted-polyps`, `dyed-resection-margins`

### Particionamento Estratificado (`seed = 42`)
* **Treino (80%):** 6.400 imagens (800 por classe) — com *Data Augmentation* online (`RandomResizedCrop`, `RandomRotation(20°)` e `RandomHorizontalFlip`).
* **Validação (10%):** 800 imagens (100 por classe) — uso exclusivo para *Early Stopping* e ranqueamento das 17 arquiteturas.
* **Teste (10%):** 800 imagens (100 por classe) — mantido integralmente isolado (*hold-out*) para avaliação final dos comitês e auditoria Grad-CAM.

---

## 🧠 Arquiteturas Avaliadas (17 Modelos — 6 Famílias)

Todas as redes foram inicializadas com pesos pré-treinados no **ImageNet** (*fine-tuning* completo), resolução de entrada `224x224`, `batch_size = 32`, até 100 épocas e *Early Stopping* com paciência de 10 épocas monitorando `val_loss`:

* **EfficientNet:** `EfficientNetB1`, `EfficientNetB2`, `EfficientNetB3`, `EfficientNetB4`
* **DenseNet:** `DenseNet121`, `DenseNet169`, `DenseNet201`
* **ResNet:** `ResNet50`, `ResNet101`, `ResNet152` *(com `Dropout(0.5)` antes da camada linear final)*
* **MobileNet:** `MobileNetV2`, `MobileNetV3-Large`
* **VGG:** `VGG16`
* **YOLOv8 (Classificação):** `YOLOv8-S`, `YOLOv8-M`, `YOLOv8-L`, `YOLOv8-X`

---

## 📊 Principais Resultados

### Top 5 Modelos Individuais na Validação (Cenário Proposto — ROI + Telea)

| Posição | Arquitetura | Acurácia | Macro F1-Score | Precisão | Recall |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1º** | **EfficientNetB3** | 93,37% | 93,37% | 93,53% | 93,37% |
| **2º** | **DenseNet169** | 92,87% | 92,87% | 93,11% | 92,87% |
| **3º** | **DenseNet121** | 92,25% | 92,25% | 92,52% | 92,25% |
| **4º** | **EfficientNetB2** | 92,25% | 92,24% | 92,46% | 92,25% |
| **5º** | **EfficientNetB1** | 92,25% | 92,23% | 92,45% | 92,25% |

### Desempenho do *Ensemble* no Conjunto de Teste Isolado (800 imagens)

| Cenário | Configuração | Acurácia | Macro F1-Score | Precisão | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** *(sem limpeza)* | Ensemble Top 5 (*Soft Voting*) | 93,63% | 93,60% | 93,79% | 93,63% |
| **Proposto** *(ROI + Telea)* | **Ensemble Top 5 (*Soft Voting*)** | **91,13%** | **91,12%** | **91,32%** | **91,13%** |

> **Destaque qualitativo (Grad-CAM):** Embora o cenário *Baseline* apresente métricas globais numericamente maiores, a auditoria visual via Grad-CAM revelou que redes treinadas em imagens brutas frequentemente concentram sua ativação no quadro verde do *ScopeGuide* (HUD). Com o pré-processamento proposto (**ROI + Telea**), o comitê quíntuplo manteve taxas de sensibilidade entre **93% e 100%** nas classes anatômicas e patológicas naturais (`normal-pylorus`: 100%, `normal-cecum`: 96%, `ulcerative-colitis`: 95%, `normal-z-line`: 93%, `polyps`: 93%), direcionando o foco espacial das redes para a mucosa real.

---

## ⚙️ Ambiente Experimental e Dependências

Os treinamentos originais foram conduzidos localmente em estação de trabalho com:
* **SO:** Windows 11 Pro
* **CPU:** Intel® Core™ i3-12100F @ 4.30 GHz
* **GPU:** NVIDIA GeForce RTX 5050 (8 GB VRAM)
* **RAM:** 16 GB
* **Python:** 3.10

### Instalação das Bibliotecas
```bash
pip install torch torchvision ultralytics opencv-python scikit-learn pandas numpy matplotlib seaborn pillow tqdm grad-cam
```

---

## 🚀 Como Executar

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/seu-usuario/seu-repositorio.git](https://github.com/seu-usuario/seu-repositorio.git)
   cd seu-repositorio
   ```
2. **Baixe a base Kvasir-V2** no [site oficial](https://datasets.simula.no/kvasir/) e extraia as 8 pastas de classes em um diretório local (ou no Google Drive, caso utilize o Google Colab).
3. **Ajuste os caminhos (`BASE_PATH` / `DIRETORIO_ORIGINAL`):** No início de cada notebook, atualize os caminhos das pastas de entrada e saída para o seu ambiente.
4. **Execute os notebooks na ordem numérica:**
   * `01_preprocessamento_roi_telea.ipynb` $\rightarrow$ gera a base limpa (`ROI + Telea`);
   * `02_treinamento_e_ensemble_kvasir_v2.ipynb` $\rightarrow$ treina as 17 redes, gera o ranking na validação e avalia os *ensembles* no teste;
   * `03_auditoria_gradcam_xai.ipynb` $\rightarrow$ gera os painéis Grad-CAM de auditoria sobre o conjunto de teste.

---

## 👨‍💻 Autoria e Orientação

* **Autor:** Jonathan dos Santos Barbosa — Bacharelado em Sistemas de Informação (UFPI / CSHNB)
* **Orientador:** Prof. Dr. José Denes Lima Araújo (UFPI / CSHNB)
* **Apoio:** Laboratório de Pesquisas Aplicadas a Visão e Inteligência Computacional (**PAVIC** — UFPI)

---

## 📝 Como Citar

Se este código ou metodologia auxiliar na sua pesquisa, você pode citar a monografia como:

```bibtex
@monography{barbosa2026diagnostico,
  author  = {Jonathan dos Santos Barbosa},
  title   = {Diagnóstico automático de imagens endoscópicas do trato gastrointestinal usando visão computacional},
  school  = {Universidade Federal do Piauí, Campus Senador Helvídio Nunes de Barros},
  year    = {2026},
  pages   = {66},
  address = {Picos, PI},
  type    = {Trabalho de Conclusão de Curso (Graduação em Sistemas de Informação)}
}

```
```

