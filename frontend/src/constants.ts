export const API_BASE =
  typeof window !== 'undefined' && window.location.port === '8000'
    ? ''
    : 'http://127.0.0.1:8000';

export const SKELETON_33: [number, number][] = [
  [1, 2], [2, 8], [8, 7], [7, 5], [5, 6],
  [2, 3], [3, 4], [4, 5],
  [8, 9], [9, 10], [10, 7],
  [27, 31], [31, 28],
  [11, 12], [12, 33], [33, 14], [14, 16],
  [12, 13], [13, 14], [14, 15], [15, 12],
  [1, 11], [11, 22], [6, 16], [16, 17],
  [22, 21], [21, 24], [24, 26], [26, 18], [18, 17],
  [21, 20], [20, 19], [19, 18],
  [24, 23], [23, 25], [25, 26],
  [30, 32], [32, 29],
];

export const SKELETON_39: [number, number][] = [
  [17, 18], [18, 1], [10, 9], [9, 8], [18, 9],
  [19, 21], [21, 22], [22, 20], [20, 19],
  [16, 31], [31, 35], [35, 11], [15, 36], [36, 37], [37, 12],
  [32, 33], [33, 34], [17, 16], [16, 15], [15, 12], [12, 11], [11, 10],
  [2, 23], [23, 27], [27, 7], [3, 28], [28, 29], [29, 6],
  [24, 25], [25, 26], [1, 2], [2, 3], [3, 6], [6, 7], [7, 8],
];

export const LEGACY39_TO_NATIVE33: Record<number, number> = {
  17: 1, 16: 2, 31: 3, 35: 4, 11: 5, 10: 6, 12: 7, 15: 8, 36: 9, 37: 10,
  32: 27, 34: 28, 33: 31,
  18: 11, 19: 12, 21: 13, 22: 14, 20: 15, 9: 16, 39: 33,
  1: 22, 2: 21, 23: 20, 27: 19, 7: 18, 8: 17, 3: 24, 28: 23, 6: 26, 29: 25,
  24: 30, 26: 29, 25: 32,
};

export const KEYPOINT_LABELS_33: Record<string, string> = {
  '1': 'P1 — Corner Haut-Gauche',
  '2': 'P2 — 18m Haut-Gauche (Ligne but)',
  '3': 'P3 — 18m Haut-Gauche (Intérieur)',
  '4': 'P4 — 18m Bas-Gauche (Intérieur)',
  '5': 'P5 — 18m Bas-Gauche (Ligne but)',
  '6': 'P6 — Corner Bas-Gauche',
  '7': 'P7 — 6m Bas-Gauche (Ligne but)',
  '8': 'P8 — 6m Haut-Gauche (Ligne but)',
  '9': 'P9 — 6m Haut-Gauche (Intérieur)',
  '10': 'P10 — 6m Bas-Gauche (Intérieur)',
  '11': 'P11 — Médiane Haut',
  '12': 'P12 — Rond Central Haut',
  '13': 'P13 — Rond Central Gauche',
  '14': 'P14 — Rond Central Bas',
  '15': 'P15 — Rond Central Droite',
  '16': 'P16 — Médiane Bas',
  '17': 'P17 — Corner Bas-Droite',
  '18': 'P18 — 18m Bas-Droite (Ligne but)',
  '19': 'P19 — 18m Bas-Droite (Intérieur)',
  '20': 'P20 — 18m Haut-Droite (Intérieur)',
  '21': 'P21 — 18m Haut-Droite (Ligne but)',
  '22': 'P22 — Corner Haut-Droite',
  '23': 'P23 — 6m Haut-Droite (Intérieur)',
  '24': 'P24 — 6m Haut-Droite (Ligne but)',
  '25': 'P25 — 6m Bas-Droite (Intérieur)',
  '26': 'P26 — 6m Bas-Droite (Ligne but)',
  '27': 'P27 — Arc 18m Gauche (Haut)',
  '28': 'P28 — Arc 18m Gauche (Bas)',
  '29': 'P29 — Arc 18m Droite (Bas)',
  '30': 'P30 — Arc 18m Droite (Haut)',
  '31': 'P31 — Sommet Arc Gauche',
  '32': 'P32 — Sommet Arc Droite',
  '33': 'P33 — Point Central',
};
