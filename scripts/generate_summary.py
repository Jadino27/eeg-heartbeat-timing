"""Generate Research Summary Word document for the supervisor."""

from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

doc = Document()

# ── Page margins ──
for section in doc.sections:
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

# ── Style helpers ──
style_normal = doc.styles['Normal']
style_normal.font.name = 'Calibri'
style_normal.font.size = Pt(11)
style_normal.paragraph_format.space_after = Pt(6)
style_normal.paragraph_format.line_spacing = 1.15

def heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)
    return h

def para(text, bold=False, italic=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    return p

def bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style='List Bullet')
    if bold_prefix:
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text)
    else:
        p.add_run(text)
    return p

def add_table(headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(10)
    # Data rows
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.rows[r + 1].cells[c]
            cell.text = str(val)
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(10)
    return table

# ═══════════════════════════════════════════════════════
# TITLE
# ═══════════════════════════════════════════════════════

title = doc.add_heading('Research Summary — Code Exploration Phase', level=0)
for run in title.runs:
    run.font.color.rgb = RGBColor(0, 0, 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('Thesis: ')
run.bold = True
run.font.size = Pt(11)
run = p.add_run('"Development of a Contrastive Learning-based Deep model for Subject-Invariant Physiological Signal Reconstruction"')
run.italic = True
run.font.size = Pt(11)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run('Jad Mahmoud — March 2026').font.size = Pt(11)

doc.add_paragraph()  # spacing

# ═══════════════════════════════════════════════════════
# 1. OVERVIEW
# ═══════════════════════════════════════════════════════

heading('1. Objective', level=1)
para('The goal of this exploration phase was to survey existing implementations related to cross-modal '
     'physiological signal processing (EEG and ECG), identify reusable code and architectures, and '
     'formulate a preliminary design for our EEG-to-ECG reconstruction model. Four papers/projects were '
     'suggested by the advisor, with a preference for diffusion-based and transformer approaches.')

# ═══════════════════════════════════════════════════════
# 2. CODE AVAILABILITY
# ═══════════════════════════════════════════════════════

heading('2. Papers Reviewed and Code Availability', level=1)

add_table(
    ['#', 'Paper / Project', 'Code Available', 'Relevance'],
    [
        ['1', 'NeuroDM — EEG-guided diffusion model for visual decoding', 'Yes (GitHub)', 'Medium-high'],
        ['2', 'neuro2vec / Neuro-BERT — Masked Fourier spectrum prediction', 'No', 'Medium'],
        ['3', 'ECG Artifacts in EEG — Wavelet-based artifact removal (2007)', 'No', 'Low'],
        ['4', 'PhysioSync — Cross-modal contrastive learning for EEG + ECG', 'Yes (GitHub)', 'Very high'],
    ]
)

doc.add_paragraph()
para('An extensive search was conducted for neuro2vec / Neuro-BERT across GitHub, Papers With Code, '
     'and author institutional pages — no official implementation exists. The neuro2vec package on PyPI '
     'is unrelated to the paper. The ECG artifacts paper (2007) also has no code and uses a wavelet-based '
     'approach tangential to our reconstruction task. This leaves NeuroDM and PhysioSync as the two '
     'codebases studied in depth.')

# ═══════════════════════════════════════════════════════
# 3. NeuroDM
# ═══════════════════════════════════════════════════════

heading('3. NeuroDM — Deep Code Analysis', level=1)

para('"Decoding and visualizing human brain activity with EEG-guided diffusion model" — '
     'Computers in Biology and Medicine, 2024. GitHub: DongguanQian/NeuroDM.', italic=True)

heading('3.1 Architecture', level=2)

para('NeuroDM is a two-stage pipeline:')

para('Stage 1 — EV-Transformer (EEG Encoder)', bold=True)
bullet('Processes raw EEG through temporal convolutions, multi-head attention, spatial convolutions, '
       'and spatio-temporal pooling.')
bullet('Key building blocks: CTBlocks (Composite Transformer Blocks) combining multi-head attention '
       'with parallel depthwise convolutions (CFE) for multi-scale feature extraction.')
bullet('Output: 512-dimensional embedding per EEG sample.')
bullet('Trained as a 40-class visual stimuli classifier; embeddings are then extracted for Stage 2.')

para('Stage 2 — EEG-Guided Diffusion Model', bold=True)
bullet('U-Net architecture with custom NeuroBlocks (depthwise convolution + StarReLU activation + '
       'time/EEG conditioning).')
bullet('EEG conditioning: 512-dim embedding projected and added to the timestep embedding, then '
       'injected into every U-Net block.')
bullet('Target: 64x64 RGB images (visual stimuli reconstruction from EEG).')
bullet('Configuration: 50 diffusion steps, L1 loss, 800 training epochs.')

heading('3.2 Data Used', level=2)

add_table(
    ['Property', 'Value'],
    [
        ['Dataset', 'Two proprietary EEG datasets (40-class and 4-class visual stimuli)'],
        ['EEG format', '.npy files, shape [samples, 440, 128] (440 timepoints, 128 channels)'],
        ['Sampling rate', '1 kHz'],
        ['Preprocessing', 'Time window [20:460], Butterworth bandpass 1-70 Hz (order 2)'],
        ['Images', 'Standard image files, normalized to [-1, 1]'],
        ['Pipeline', 'Stage 1 saves 512-dim embeddings as .npy; Stage 2 loads them as conditioning'],
    ]
)

heading('3.3 Reusable Components', level=2)

bullet('EV-Transformer EEG encoder', bold_prefix='')
bullet('', bold_prefix='EV-Transformer EEG encoder: ')
# redo bullets properly
doc.paragraphs[-1]._element.getparent().remove(doc.paragraphs[-1]._element)
doc.paragraphs[-1]._element.getparent().remove(doc.paragraphs[-1]._element)

bullet(' strong temporal-spatial feature extraction, produces compact 512-dim embeddings.', bold_prefix='EV-Transformer EEG encoder —')
bullet(' effective separation of temporal and spatial processing via parallel depthwise convolutions.', bold_prefix='CTBlock architecture —')
bullet(' Butterworth bandpass filtering is standard for EEG.', bold_prefix='Preprocessing pipeline —')
bullet(' efficient depthwise conv + learnable activation, good building block for decoders.', bold_prefix='NeuroBlock —')

heading('3.4 Limitations for Our Task', level=2)

bullet('Diffusion model targets 2D images, not 1D ECG waveforms — all 2D convolutions would need 1D equivalents.')
bullet('No contrastive learning component — would need to add cross-modal alignment.')
bullet('No subject-invariance mechanism — classification-based embedding may overfit to subjects.')
bullet('Dataset uses 128 EEG channels — our university dataset will likely have a different channel configuration.')

# ═══════════════════════════════════════════════════════
# 4. PhysioSync
# ═══════════════════════════════════════════════════════

heading('4. PhysioSync — Deep Code Analysis', level=1)

para('"Temporal and Cross-Modal Contrastive Learning Inspired by Physiological Synchronization" — '
     'IEEE Transactions on Computational Social Systems, 2025. GitHub: MSA-LMC/PhysioSync.', italic=True)

para('PhysioSync is the most relevant existing codebase for our thesis. It implements cross-modal '
     'contrastive learning between EEG and peripheral physiological signals (including ECG), which '
     'directly aligns with our approach.')

heading('4.1 Architecture', level=2)

para('Symmetric Transformer Encoders (for both EEG and ECG)', bold=True)
bullet('Input: raw signal (batch, 1, window_size, channels).')
bullet('MultiViewEmbedding: flattened input passed through two linear layers with sigmoid gating, '
       'producing 3 "views" of embed_dim=128.')
bullet('A learnable [CLS] token is prepended; positional and type embeddings are added.')
bullet('3 Transformer blocks with 4-head attention, MLP with 4x expansion, DropPath, and layer scaling.')
bullet('Two output modes: (a) contrast mode — projection head (512 to 4096) for contrastive loss, '
       'plus 512-dim flat representation; (b) embedding mode — 512-dim flat representation only.')

para('Cross-Modal Consistency Alignment (CM-CA)', bold=True)
bullet('Projects EEG and ECG embeddings to 1024-dim space with batch normalization.')
bullet('Swaps the first half of the batch between modalities (modality swapping).')
bullet('Computes InfoNCE loss on the swapped representations.')
bullet('Effect: forces EEG and ECG from the same subject/stimulus to align in embedding space.')

para('Long- and Short-Term Temporal Contrastive Learning (LS-TCL)', bold=True)
bullet('InfoNCE with subject-stratified normalization (normalizes per-subject, promoting subject-invariance).')
bullet('n_views=2 (two augmented views per sample), temperature=0.07.')
bullet('Data augmentation: amplitude scaling (0.7-1.3x) + Gaussian noise (SNR=5 dB), producing '
       '6 augmented versions per sample.')

para('Combined Pre-training Loss', bold=True)
p = doc.add_paragraph()
run = p.add_run('L_total = 0.5 * L_LS-TCL(eeg) + 0.5 * L_LS-TCL(ecg) + L_CM-CA')
run.italic = True

para('Fine-tuning — Confidence-Weighted Fusion', bold=True)
bullet('Per-modality classification produces confidence scores (max of softmax output).')
bullet('Embeddings are weighted by confidence, concatenated (1024-dim), then passed through FC layers.')
bullet('10 epochs, CosineAnnealingWarmRestarts scheduler.')

heading('4.2 Data Used', level=2)

para('PhysioSync uses two public emotion recognition datasets. DREAMER is the most relevant for us '
     'since it contains synchronized EEG + ECG pairs.')

para('DREAMER Dataset (most relevant)', bold=True)

add_table(
    ['Property', 'Value'],
    [
        ['Subjects', '23'],
        ['EEG channels', '14'],
        ['ECG channels', '2'],
        ['Sampling rate', '128 Hz'],
        ['Stimuli', '18 videos per subject'],
        ['Raw samples per video', '7680 (60 seconds)'],
        ['Window size', '128 samples (1 second)'],
        ['Preprocessing', 'Baseline subtraction (stimulus - baseline), mean/std normalization'],
        ['Windowing', 'Non-overlapping 128-sample windows'],
        ['Output shapes', 'EEG: (n, 1, 128, 14), ECG: (n, 1, 128, 2)'],
        ['Labels', 'Arousal (binary), Valence (binary), 4-class (arousal x valence)'],
        ['Storage', 'Pickled numpy arrays (.pkl)'],
    ]
)

doc.add_paragraph()
para('DEAP Dataset (secondary reference)', bold=True)

add_table(
    ['Property', 'Value'],
    [
        ['Subjects', '32'],
        ['EEG channels', '32'],
        ['Peripheral signal', 'GSR (1 channel) — no ECG'],
        ['Sampling rate', '128 Hz'],
        ['Window sizes', '1s (128 samples) and 5s (640 samples)'],
        ['Labels', 'Arousal, Valence (binary)'],
    ]
)

doc.add_paragraph()
para('Evaluation Protocols', bold=True)
bullet(' Train on N-1 subjects, test on held-out subject '
       '(23 folds for DREAMER, 32 for DEAP). This is the standard protocol for subject-invariant claims.',
       bold_prefix='Cross-subject (LOSO):')
bullet(' Train/test split within each subject\'s data. Easier, but does not test generalization '
       'across subjects.', bold_prefix='Within-subject (Dependent):')

heading('4.3 Reusable Components', level=2)

bullet(' exactly what we need for cross-modal EEG-ECG alignment.',
       bold_prefix='Full contrastive pre-training pipeline (CM-CA + LS-TCL) —')
bullet(' already processes synchronized EEG + ECG pairs with preprocessing.',
       bold_prefix='DREAMER data pipeline —')
bullet(' key mechanism for subject-invariance.',
       bold_prefix='Subject-stratified normalization —')
bullet(' scaling + SNR-based noise injection.',
       bold_prefix='Data augmentation strategy —')
bullet(' standard for subject-invariant evaluation.',
       bold_prefix='LOSO evaluation protocol —')

heading('4.4 Required Modifications', level=2)

bullet('Replace the classification head with an ECG reconstruction decoder.')
bullet('Change fine-tuning objective from CrossEntropy to reconstruction loss (MSE/MAE + spectral).')
bullet('Encoder output (512-dim flat vector) may need to be adapted to a sequence representation '
       'for temporal reconstruction.')
bullet('Projection head (4096-dim) may be larger than necessary — could be simplified.')

# ═══════════════════════════════════════════════════════
# 5. Additional relevant work
# ═══════════════════════════════════════════════════════

heading('5. Additional Relevant Work (No Code Available)', level=1)

para('During the exploration, additional papers were found that inform our architecture design, '
     'although none have publicly available code.')

para('MICCAI 2025 — Cross-Modal Contrastive Learning for Emotion Recognition', bold=True)
bullet('Aligns an ECG encoder to a frozen EEG encoder via contrastive learning.')
bullet('', bold_prefix='Key technique — Temporal Patch Shuffle: ')
doc.paragraphs[-1].runs[-1].text = ''
p = doc.paragraphs[-1]
p.runs[-1].text = 'Key technique — Temporal Patch Shuffle: '
run = p.add_run('segments EEG and ECG into non-overlapping patches, shuffles them in the same order '
                'for both modalities. Forces the model to learn local patch-level features rather than '
                'relying on global temporal order.')
bullet('Two-level contrastive alignment: sequence-level InfoNCE + patch-level InfoNCE.')
bullet('Conceptually the inverse of our task: they use EEG to teach ECG for classification; '
       'we use EEG to reconstruct ECG.')
bullet('Evaluated on DREAMER and AMIGOS datasets. No code available (GitHub placeholder only).')

doc.add_paragraph()
para('Brant-X — Unified Physiological Signal Alignment Framework', bold=True)
bullet('Uses a pre-trained EEG foundation model (Brant-2, 1B parameters) as frozen encoder.')
bullet('Trains peripheral signal encoders via two-level alignment (patch-level + sequence-level InfoNCE).')
bullet('359 recordings from 267 subjects (CAP, ISRUC, HMC datasets) with EEG, EOG, ECG, EMG.')
bullet('Focuses on classification, not reconstruction, but the alignment framework is directly reusable.')

# ═══════════════════════════════════════════════════════
# 6. Proposed Architecture
# ═══════════════════════════════════════════════════════

heading('6. Proposed Architecture — Adaptation Strategy', level=1)

para('Based on the code exploration, the plan is to use PhysioSync\'s DREAMER pipeline as the base '
     'and adapt it for ECG reconstruction rather than emotion classification.')

heading('6.1 Phase 1 — Contrastive Pre-training (from PhysioSync)', level=2)

para('Keep the existing pipeline:')
bullet('Symmetric transformer encoders for EEG and ECG.')
bullet('CM-CA for cross-modal alignment (modality swapping + InfoNCE).')
bullet('LS-TCL with subject-stratified normalization for subject-invariance.')
bullet('Combined loss: 0.5 * L_eeg + 0.5 * L_ecg + L_cross-modal.')

para('Potential enhancements from other papers:')
bullet(' add patch-level contrastive loss alongside sequence-level (from MICCAI / Brant-X).',
       bold_prefix='Two-level alignment:')
bullet(' augmentation that forces local feature learning (from MICCAI).',
       bold_prefix='Temporal Patch Shuffle:')

heading('6.2 Phase 2 — ECG Reconstruction (new component)', level=2)

para('Replace the classification head with a reconstruction decoder:')
bullet('Input: EEG embedding (512-dim) from the pre-trained encoder.')
bullet('Output: Reconstructed ECG waveform.')
bullet('Decoder options: linear projection, 1D ConvTranspose, or transformer decoder.')
bullet('Loss: MSE/MAE + optional spectral loss (frequency domain fidelity).')

heading('6.3 EEG Encoder Options', level=2)

add_table(
    ['Option', 'Source', 'Pros', 'Cons'],
    [
        ['A', 'PhysioSync transformer', 'Simpler, proven for EEG-ECG alignment', 'Flattens input, loses temporal structure'],
        ['B', 'NeuroDM EV-Transformer', 'Stronger temporal-spatial processing', 'More complex, designed for 128 channels'],
        ['C', 'Hybrid', 'Best of both: CTBlock + multi-view embedding', 'Needs custom integration'],
    ]
)

# ═══════════════════════════════════════════════════════
# 7. Dataset Adaptation
# ═══════════════════════════════════════════════════════

heading('7. Adapting to the University Dataset', level=1)

para('The university dataset will differ from DREAMER and DEAP. The following parameters will need '
     'to be adapted once the dataset is received:')

add_table(
    ['Parameter', 'DREAMER (PhysioSync)', 'University Dataset'],
    [
        ['EEG channels', '14', 'TBD'],
        ['ECG channels', '2', 'TBD'],
        ['Sampling rate', '128 Hz', 'TBD'],
        ['Recording format', 'MATLAB struct', 'TBD'],
        ['Number of subjects', '23', 'TBD'],
    ]
)

doc.add_paragraph()
para('Required adaptations:', bold=True)

p = doc.add_paragraph(style='List Number')
run = p.add_run('Preprocessing script: ')
run.bold = True
p.add_run('Rewrite the data loading to parse the university dataset format. Keep the general pipeline '
          '(baseline subtraction, normalization, windowing) but adjust for the actual channel count, '
          'sampling rate, and file format.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('Encoder input dimensions: ')
run.bold = True
p.add_run('PhysioSync computes input_dim = window_size x n_channels (e.g., 128 x 14 = 1792 for '
          'DREAMER EEG). This must be recalculated for the university data.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('Window size: ')
run.bold = True
p.add_run('Currently 128 samples (1 second at 128 Hz). If the university data has a different '
          'sampling rate, the window size needs adjustment to maintain the same temporal duration.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('Augmentation parameters: ')
run.bold = True
p.add_run('Scaling range (0.7-1.3x) and noise level (SNR=5 dB) may need tuning for different '
          'signal characteristics.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('Evaluation protocol: ')
run.bold = True
p.add_run('LOSO with fold count equal to number of subjects. The cross-subject protocol is essential '
          'for subject-invariance claims.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('Labels: ')
run.bold = True
p.add_run('PhysioSync uses emotion labels (arousal/valence). For reconstruction, we do not need '
          'categorical labels — the ECG signal itself is the target. However, subject IDs are needed '
          'for LOSO splitting and subject-stratified normalization.')

# ═══════════════════════════════════════════════════════
# 8. Key Decisions
# ═══════════════════════════════════════════════════════

heading('8. Summary of Key Decisions', level=1)

p = doc.add_paragraph(style='List Number')
run = p.add_run('PhysioSync (DREAMER config) is the code base')
run.bold = True
p.add_run(' — it already implements cross-modal contrastive learning for EEG + ECG pairs.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('NeuroDM provides reusable components')
run.bold = True
p.add_run(' — particularly the EV-Transformer encoder and NeuroBlock, which could enhance the architecture.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('neuro2vec/Neuro-BERT and ECG artifacts paper are deprioritized')
run.bold = True
p.add_run(' — no code available, and less relevant approaches.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('Core modification: classification to reconstruction')
run.bold = True
p.add_run(' — replace the emotion classifier with an ECG reconstruction decoder.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('Contrastive pre-training stays')
run.bold = True
p.add_run(' — CM-CA and LS-TCL provide the subject-invariant cross-modal representations that are '
          'central to the thesis.')

p = doc.add_paragraph(style='List Number')
run = p.add_run('Wait for university dataset')
run.bold = True
p.add_run(' — the PhysioSync DREAMER pipeline provides the template, but final preprocessing code '
          'depends on the dataset format and characteristics.')

# ═══════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════

output_path = '/home/jadmahmoud/ClaudeWorkspace/Tesi/Research_Summary.docx'
doc.save(output_path)
print(f'Saved to {output_path}')
