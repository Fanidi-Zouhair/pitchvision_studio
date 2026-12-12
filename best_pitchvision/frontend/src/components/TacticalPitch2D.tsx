import { For, Show } from 'solid-js';
import type { Player2D } from '../types';

interface Props {
  fov: [number, number][];
  kpts2d: [number, number, number][];
  players: Player2D[];
  ball: [number, number] | null;
  status: string;
  reprojPx: number;
}

const PAD_X = 36;
const PAD_Y = 30;
const PW = 528;
const PH = 340;
const sx = (x: number) => PAD_X + (x / 105) * PW;
const sy = (y: number) => PAD_Y + (y / 68) * PH;
const sr = (r: number) => (r / 105) * PW;

const rArc = sr(9.15);
const dyArc = Math.sqrt(9.15 * 9.15 - 5.5 * 5.5);
const leftArcPath = `M ${sx(16.5)} ${sy(34 - dyArc)} A ${rArc} ${rArc} 0 0 1 ${sx(16.5)} ${sy(34 + dyArc)}`;
const rightArcPath = `M ${sx(88.5)} ${sy(34 - dyArc)} A ${rArc} ${rArc} 0 0 0 ${sx(88.5)} ${sy(34 + dyArc)}`;
const grassStripes = Array.from({ length: 12 }, (_, i) => i);

export default function TacticalPitch2D(props: Props) {
  const statusColor = () =>
    props.status === 'OK' ? '#22c55e' : props.status === 'HOLD' ? '#f59e0b' : '#64748b';

  const fovPoints = () =>
    props.fov.length >= 3 ? props.fov.map(([x, y]) => `${sx(x)},${sy(y)}`).join(' ') : '';

  const teamColor = (team: string) =>
    team === 'A' ? '#38bdf8' : team === 'B' ? '#f43f5e' : team === 'P' ? '#22d3ee' : '#eab308';

  const countA = () => props.players.filter((p) => p.team === 'A').length;
  const countB = () => props.players.filter((p) => p.team === 'B').length;
  const countRef = () => props.players.filter((p) => p.team === 'REF').length;

  return (
    <div class="pv-card" style={{ padding: '12px' }}>
      <div
        style={{
          display: 'flex',
          'justify-content': 'space-between',
          'align-items': 'center',
          'margin-bottom': '8px',
          padding: '0 2px',
          gap: '8px',
        }}
      >
        <div style={{ display: 'flex', 'align-items': 'center', gap: '10px', 'flex-wrap': 'wrap' }}>
          <span style={{ 'font-size': '11px', 'font-weight': 700, 'letter-spacing': '0.9px', color: '#94a3b8', 'text-transform': 'uppercase' }}>
            2D Tactical Radar
          </span>
          <div class="pv-mono" style={{ display: 'inline-flex', gap: '8px', 'font-size': '10.5px', color: '#cbd5e1' }}>
            <span style={{ display: 'inline-flex', 'align-items': 'center', gap: '4px' }}>
              <span style={{ width: '7px', height: '7px', 'border-radius': '50%', background: '#38bdf8' }} /> A:{countA()}
            </span>
            <span style={{ display: 'inline-flex', 'align-items': 'center', gap: '4px' }}>
              <span style={{ width: '7px', height: '7px', 'border-radius': '50%', background: '#f43f5e' }} /> B:{countB()}
            </span>
            <span style={{ display: 'inline-flex', 'align-items': 'center', gap: '4px' }}>
              <span style={{ width: '7px', height: '7px', 'border-radius': '50%', background: '#eab308' }} /> R:{countRef()}
            </span>
          </div>
        </div>
        <span
          class="pv-mono"
          style={{
            display: 'inline-flex',
            'align-items': 'center',
            gap: '6px',
            'font-size': '10.5px',
            'font-weight': 700,
            padding: '3px 9px',
            'border-radius': '999px',
            background: 'rgba(15, 23, 42, 0.9)',
            border: `1px solid ${statusColor()}55`,
            color: statusColor(),
          }}
        >
          <span style={{ width: '6px', height: '6px', 'border-radius': '50%', background: statusColor() }} />
          {props.status === 'OK' ? `LOCKED • ${Number(props.reprojPx || 0).toFixed(1)}px` : props.status}
        </span>
      </div>

      <svg viewBox="0 0 600 400" style={{ width: '100%', display: 'block', 'border-radius': '10px' }}>
        <defs>
          <radialGradient id="stadiumGlow" cx="50%" cy="50%" r="70%">
            <stop offset="0%" stop-color="#1e6b32" stop-opacity="0.18" />
            <stop offset="100%" stop-color="#07140b" stop-opacity="0.55" />
          </radialGradient>
          <linearGradient id="fovGrad" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.32" />
            <stop offset="100%" stop-color="#0ea5e9" stop-opacity="0.10" />
          </linearGradient>
          <clipPath id="pitchClip">
            <rect x={PAD_X - 4} y={PAD_Y - 4} width={PW + 8} height={PH + 8} rx="4" />
          </clipPath>
        </defs>

        <rect x="0" y="0" width="600" height="400" rx="10" fill="#102b18" />
        <For each={grassStripes}>
          {(i) => (
            <rect
              x={PAD_X + (i * PW) / 12}
              y={PAD_Y}
              width={PW / 12 + 0.5}
              height={PH}
              fill={i % 2 === 0 ? '#1f6c34' : '#195a2b'}
            />
          )}
        </For>
        <rect x={PAD_X} y={PAD_Y} width={PW} height={PH} fill="url(#stadiumGlow)" />

        <Show when={fovPoints().length > 0}>
          <g clip-path="url(#pitchClip)">
            <polygon points={fovPoints()} fill="url(#fovGrad)" stroke="#38bdf8" stroke-width="1.8" stroke-linejoin="round" />
          </g>
        </Show>

        <g fill="none" stroke="rgba(241, 248, 242, 0.92)" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
          <rect x={PAD_X} y={PAD_Y} width={PW} height={PH} />
          <line x1={sx(52.5)} y1={PAD_Y} x2={sx(52.5)} y2={PAD_Y + PH} />
          <circle cx={sx(52.5)} cy={sy(34)} r={sr(9.15)} />
          <rect x={sx(0)} y={sy(13.84)} width={sx(16.5) - sx(0)} height={sy(54.16) - sy(13.84)} />
          <rect x={sx(0)} y={sy(24.84)} width={sx(5.5) - sx(0)} height={sy(43.16) - sy(24.84)} />
          <path d={leftArcPath} />
          <rect x={sx(88.5)} y={sy(13.84)} width={sx(105) - sx(88.5)} height={sy(54.16) - sy(13.84)} />
          <rect x={sx(99.5)} y={sy(24.84)} width={sx(105) - sx(99.5)} height={sy(43.16) - sy(24.84)} />
          <path d={rightArcPath} />
          <path d={`M ${sx(0) + 7} ${sy(0)} A 7 7 0 0 1 ${sx(0)} ${sy(0) + 7}`} />
          <path d={`M ${sx(0)} ${sy(68) - 7} A 7 7 0 0 1 ${sx(0) + 7} ${sy(68)}`} />
          <path d={`M ${sx(105) - 7} ${sy(0)} A 7 7 0 0 0 ${sx(105)} ${sy(0) + 7}`} />
          <path d={`M ${sx(105)} ${sy(68) - 7} A 7 7 0 0 0 ${sx(105) - 7} ${sy(68)}`} />
        </g>

        <g fill="rgba(255,255,255,0.10)" stroke="rgba(226,232,240,0.8)" stroke-width="1.5">
          <rect x={sx(0) - 11} y={sy(30.34)} width="11" height={sy(37.66) - sy(30.34)} rx="1.5" />
          <rect x={sx(105)} y={sy(30.34)} width="11" height={sy(37.66) - sy(30.34)} rx="1.5" />
        </g>

        <circle cx={sx(52.5)} cy={sy(34)} r="2.8" fill="#f8fafc" />
        <circle cx={sx(11)} cy={sy(34)} r="2.2" fill="#f8fafc" />
        <circle cx={sx(94)} cy={sy(34)} r="2.2" fill="#f8fafc" />

        <For each={props.kpts2d}>
          {([x, y, conf]) => (
            <g>
              <circle cx={sx(x)} cy={sy(y)} r="5.5" fill="rgba(34, 197, 94, 0.25)" />
              <circle
                cx={sx(x)}
                cy={sy(y)}
                r="3.2"
                fill={conf >= 0.5 ? '#4ade80' : '#facc15'}
                stroke="#052e16"
                stroke-width="1.2"
              />
            </g>
          )}
        </For>

        <For each={props.players}>
          {(p) => (
            <circle
              cx={sx(p.x)}
              cy={sy(p.y)}
              r="6.2"
              fill={teamColor(p.team)}
              stroke="#ffffff"
              stroke-width="1.6"
            />
          )}
        </For>

        <Show when={props.ball}>
          {(b) => (
            <circle cx={sx(b()[0])} cy={sy(b()[1])} r="4.8" fill="#fde047" stroke="#0f172a" stroke-width="1.6" />
          )}
        </Show>
      </svg>
    </div>
  );
}
