import type { EvidenceMatrixCellField } from '../../api/chat'

export interface EvidenceMatrixDimensionTemplate {
  id: string
  nameZh: string
  nameEn: string
  isCustom?: boolean
  labelsZh: Record<EvidenceMatrixCellField, string>
  labelsEn: Record<EvidenceMatrixCellField, string>
  focus: Partial<Record<EvidenceMatrixCellField, string>>
}

const CUSTOM_TEMPLATES_STORAGE_KEY = 'kb.evidenceMatrix.customTemplates.v1'
const FOCUS_BLOCK_RE = /\[(?:维度焦点|Dimension\s+Focus)\s*\|\s*([^\]]+)\]/gi

export const BUILTIN_MATRIX_TEMPLATES: EvidenceMatrixDimensionTemplate[] = [
  {
    id: 'general',
    nameZh: '通用学术证据核验（默认）',
    nameEn: 'General Academic Verification (Default)',
    labelsZh: {
      method: '核心方法',
      dataset_or_experiment: '数据集或实验',
      metric: '评估指标',
      key_result: '关键结果',
      limitation: '局限与边界',
    },
    labelsEn: {
      method: 'Method',
      dataset_or_experiment: 'Dataset / Experiment',
      metric: 'Metrics',
      key_result: 'Key Result',
      limitation: 'Limitations',
    },
    focus: {},
  },
  {
    id: 'optics',
    nameZh: '光学与计算成像（波长 / 调制器 / 采样率 / 帧率）',
    nameEn: 'Optical & Computational Imaging (Wavelength / SLM / Ratio / FPS)',
    labelsZh: {
      method: '调制与重建原理',
      dataset_or_experiment: '光路装置与工作波长',
      metric: '采样率与成像指标',
      key_result: '实测分辨率与帧率',
      limitation: '光通量与速度瓶颈',
    },
    labelsEn: {
      method: 'Modulation & Reconstruction',
      dataset_or_experiment: 'Optical Setup & Wavelength',
      metric: 'Sampling Ratio & Metrics',
      key_result: 'Resolution & Frame Rate',
      limitation: 'Photon & Speed Bottlenecks',
    },
    focus: {
      method: 'spatial light modulator DMD Hadamard Fourier compressive sensing reconstruction',
      dataset_or_experiment: 'experimental setup apparatus wavelength nm laser LED DMD APD detector camera',
      metric: 'sampling ratio CS ratio PSNR SSIM spatial resolution FPS frame rate',
      key_result: 'achieves fps Hz dB spatial resolution reconstruction time',
      limitation: 'trade-off acquisition time noise alignment photobleaching bandwidth limitation',
    },
  },
  {
    id: 'ml_cv',
    nameZh: '深度学习与视觉算法（架构 / 基准集 / 算力 / 收益）',
    nameEn: 'Deep Learning & Vision (Backbone / Benchmark / FLOPs / Gain)',
    labelsZh: {
      method: '网络架构与核心模块',
      dataset_or_experiment: '训练与评测基准集',
      metric: '精度与算力开销指标',
      key_result: 'SOTA 对比与消融收益',
      limitation: '泛化与资源局限',
    },
    labelsEn: {
      method: 'Architecture & Modules',
      dataset_or_experiment: 'Benchmarks & Training',
      metric: 'Accuracy & Compute Metrics',
      key_result: 'Benchmark & Ablation Gains',
      limitation: 'Generalization & Cost Limits',
    },
    focus: {
      method: 'architecture backbone transformer attention CNN loss module framework',
      dataset_or_experiment: 'benchmark dataset training test evaluation resolution samples',
      metric: 'PSNR SSIM mAP Accuracy F1 Params FLOPs GFLOPs MACs latency',
      key_result: 'outperforms achieves dB gain improvement ablation state-of-the-art',
      limitation: 'limitation failure case computational cost memory domain shift',
    },
  },
  {
    id: 'biomed',
    nameZh: '生物显微与医学成像（模态 / 活体样本 / 分辨率 / 光毒性）',
    nameEn: 'Biomedical & Microscopy (Modality / Sample / Resolution / Phototoxicity)',
    labelsZh: {
      method: '成像模态与检测机制',
      dataset_or_experiment: '生物样本与物镜条件',
      metric: '时空分辨率与信噪比',
      key_result: '厚样本/活体成像结果',
      limitation: '光漂白与穿透深度限制',
    },
    labelsEn: {
      method: 'Imaging Modality & Mechanism',
      dataset_or_experiment: 'Biological Sample & Optics',
      metric: 'Spatiotemporal Resolution & SNR',
      key_result: 'Live-Cell / Deep-Tissue Results',
      limitation: 'Phototoxicity & Depth Limits',
    },
    focus: {
      method: 'microscopy imaging modality super-resolution interferometric fluorescence reconstruction',
      dataset_or_experiment: 'live cell biological tissue phantom numerical aperture NA excitation wavelength',
      metric: 'lateral axial resolution nm um SNR contrast photon budget frame time',
      key_result: 'achieves resolution fold improvement penetration depth live-cell',
      limitation: 'phototoxicity photobleaching scattering thick sample aberration motion',
    },
  },
]

export function loadCustomMatrixTemplates(): EvidenceMatrixDimensionTemplate[] {
  try {
    const raw = window.localStorage.getItem(CUSTOM_TEMPLATES_STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.filter((item) => item && typeof item.id === 'string' && item.labelsZh && item.labelsEn)
  } catch {
    return []
  }
}

export function saveCustomMatrixTemplates(items: EvidenceMatrixDimensionTemplate[]): void {
  try {
    window.localStorage.setItem(CUSTOM_TEMPLATES_STORAGE_KEY, JSON.stringify(items.slice(0, 16)))
  } catch {
    // ignore storage quota errors
  }
}

export function applyTemplateFocusToObjective(
  currentObjective: string,
  focus: Partial<Record<EvidenceMatrixCellField, string>>,
  isZh: boolean,
): string {
  const clean = String(currentObjective || '').replace(FOCUS_BLOCK_RE, '').trim()
  const parts = (['method', 'dataset_or_experiment', 'metric', 'key_result', 'limitation'] as const)
    .map((field) => {
      const val = String(focus[field] || '').replace(/[[\]|]/g, ' ').trim()
      return val ? `${field}: ${val}` : ''
    })
    .filter(Boolean)
  if (parts.length === 0) return clean
  const header = isZh ? '维度焦点' : 'Dimension Focus'
  const directive = `[${header} | ${parts.join(' | ')}]`
  return clean ? `${clean}\n${directive}` : directive
}
