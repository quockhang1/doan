/**
 * Clean White 2D Warehouse Map Renderer (Staggered 4 Points: A, B, C, D)
 * Asymmetric layout so each road has a distinct distance and A* shortest paths are visually clear.
 * Compass heading convention (matching robot/kinematics.py):
 *   0° = North (+Y / UP), 90° = East (+X / RIGHT), 180° = South (-Y / DOWN), 270° = West (-X / LEFT)
 */

class WarehouseMapCanvas {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');

        this.nodes = {};
        this.edges = [];
        this.activePath = [];
        this.physicalActions = [];
        this.blockedNodes = new Set();
        this.robotPos = { x: 0.50, y: 0.75, angle: 0 };
        this.onStationClick = null;

        // Metric space (3.0m x 3.0m)
        this.yardWidthM = 3.0;
        this.yardHeightM = 3.0;
        this.paddingPx = 44;

        // Asymmetric 4 warehouse points (synced automatically with backend /api/map/waypoints)
        this.stations = [
            { id: 'WP_KHO_A', code: 'A', label: 'Kho A', x_m: 0.55, y_m: 2.20 },
            { id: 'WP_KHO_B', code: 'B', label: 'Kho B', x_m: 1.70, y_m: 2.55 },
            { id: 'WP_KHO_C', code: 'C', label: 'Kho C', x_m: 2.55, y_m: 1.05 },
            { id: 'WP_KHO_D', code: 'D', label: 'Kho D', x_m: 0.50, y_m: 0.75 }
        ];

        this.initResize();
        this.bindClickEvents();
    }

    initResize() {
        this.canvas.width = 720;
        this.canvas.height = 720;
    }

    setOnStationClick(callback) {
        this.onStationClick = callback;
    }

    bindClickEvents() {
        if (!this.canvas) return;
        this.canvas.style.cursor = 'pointer';
        this.canvas.addEventListener('click', (e) => {
            if (typeof this.onStationClick !== 'function') return;
            const rect = this.canvas.getBoundingClientRect();
            const scaleX = this.canvas.width / rect.width;
            const scaleY = this.canvas.height / rect.height;
            const cx = (e.clientX - rect.left) * scaleX;
            const cy = (e.clientY - rect.top) * scaleY;

            for (const st of this.stations) {
                const pos = this.toCanvasCoords(st.x_m, st.y_m);
                if (Math.hypot(cx - pos.x, cy - pos.y) <= 64) {
                    this.onStationClick(st.id, st.code);
                    break;
                }
            }
        });
    }

    /**
     * Converts metric coordinates (x_m, y_m) to canvas pixel coordinates.
     * Y is inverted so Y=0 is bottom (South) and Y=3 is top (North).
     */
    toCanvasCoords(x_m, y_m) {
        const usableW = this.canvas.width - this.paddingPx * 2;
        const usableH = this.canvas.height - this.paddingPx * 2;
        const px = this.paddingPx + (x_m / this.yardWidthM) * usableW;
        const py = this.canvas.height - this.paddingPx - (y_m / this.yardHeightM) * usableH;
        return { x: px, y: py };
    }

    setGraphData(nodes, edges) {
        this.nodes = nodes || {};
        this.edges = edges || [];
        // Sync station coordinates from backend graph so canvas always matches A* math
        this.stations.forEach(st => {
            if (this.nodes[st.id]) {
                st.x_m = Number(this.nodes[st.id].x);
                st.y_m = Number(this.nodes[st.id].y);
            }
        });
        this.draw();
    }

    setActivePath(pathCoords, physicalActions = []) {
        this.activePath = pathCoords || [];
        this.physicalActions = physicalActions || [];
        this.draw();
    }

    setRobotPosition(x_m, y_m, angle = 0) {
        this.robotPos = { x: x_m, y: y_m, angle: angle };
        this.draw();
    }

    toggleBlockNode(nodeId) {
        if (this.blockedNodes.has(nodeId)) {
            this.blockedNodes.delete(nodeId);
        } else {
            this.blockedNodes.add(nodeId);
        }
        this.draw();
    }

    normalizeStationId(nodeId) {
        if (!nodeId) return null;
        const up = String(nodeId).toUpperCase();
        if (up.includes('_A') || up.includes('RACK_A')) return 'WP_KHO_A';
        if (up.includes('_B') || up.includes('RACK_B')) return 'WP_KHO_B';
        if (up.includes('_C') || up.includes('RACK_C')) return 'WP_KHO_C';
        if (up.includes('_D') || up.includes('RACK_D') || up === 'WP_BASE') return 'WP_KHO_D';
        return null;
    }

    drawRoundedRect(ctx, x, y, w, h, r) {
        ctx.beginPath();
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + r);
        ctx.lineTo(x + w, y + h - r);
        ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        ctx.lineTo(x + r, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - r);
        ctx.lineTo(x, y + r);
        ctx.quadraticCurveTo(x, y, x + r, y);
        ctx.closePath();
    }

    draw() {
        const ctx = this.ctx;
        ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

        this.drawBackground(ctx);
        this.drawCorridors(ctx);
        this.drawActivePath(ctx);
        this.drawStations(ctx);
        this.drawRobot(ctx);
    }

    drawBackground(ctx) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

        const p0 = this.toCanvasCoords(0, 0);
        const pTop = this.toCanvasCoords(this.yardWidthM, this.yardHeightM);
        const yardW = pTop.x - p0.x;
        const yardH = p0.y - pTop.y;

        this.drawRoundedRect(ctx, p0.x, pTop.y, yardW, yardH, 12);
        ctx.fillStyle = '#f8fafc';
        ctx.fill();
        ctx.strokeStyle = '#cbd5e1';
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Subtle 1m reference grid
        ctx.strokeStyle = '#e2e8f0';
        ctx.lineWidth = 1;
        for (let m = 1; m <= 2; m++) {
            const pv1 = this.toCanvasCoords(m, 0);
            const pv2 = this.toCanvasCoords(m, this.yardHeightM);
            ctx.beginPath();
            ctx.moveTo(pv1.x, pv1.y);
            ctx.lineTo(pv2.x, pv2.y);
            ctx.stroke();

            const ph1 = this.toCanvasCoords(0, m);
            const ph2 = this.toCanvasCoords(this.yardWidthM, m);
            ctx.beginPath();
            ctx.moveTo(ph1.x, ph1.y);
            ctx.lineTo(ph2.x, ph2.y);
            ctx.stroke();
        }
    }

    drawCorridors(ctx) {
        const pairs = [
            [this.stations[0], this.stations[1]], // A - B
            [this.stations[1], this.stations[2]], // B - C
            [this.stations[2], this.stations[3]], // C - D
            [this.stations[3], this.stations[0]]  // D - A
        ];

        ctx.save();

        // Draw connecting roads
        ctx.strokeStyle = '#cbd5e1';
        ctx.lineWidth = 4;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        pairs.forEach(([s1, s2]) => {
            const p1 = this.toCanvasCoords(s1.x_m, s1.y_m);
            const p2 = this.toCanvasCoords(s2.x_m, s2.y_m);
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();
        });

        // Draw clear distance pills on each edge so A* shortest-path math is transparent
        const centerX = this.canvas.width / 2;
        const centerY = this.canvas.height / 2;

        pairs.forEach(([s1, s2]) => {
            const p1 = this.toCanvasCoords(s1.x_m, s1.y_m);
            const p2 = this.toCanvasCoords(s2.x_m, s2.y_m);
            const distM = Math.hypot(s2.x_m - s1.x_m, s2.y_m - s1.y_m).toFixed(2);

            const midX = (p1.x + p2.x) / 2;
            const midY = (p1.y + p2.y) / 2;

            // Offset label slightly outward from center so it never sits on top of the active path arrow
            const dx = p2.x - p1.x;
            const dy = p2.y - p1.y;
            const len = Math.hypot(dx, dy) || 1;
            let nx = -dy / len;
            let ny = dx / len;
            if ((midX + nx * 20 - centerX) ** 2 + (midY + ny * 20 - centerY) ** 2 <
                (midX - nx * 20 - centerX) ** 2 + (midY - ny * 20 - centerY) ** 2) {
                nx = -nx;
                ny = -ny;
            }
            const lx = midX + nx * 24;
            const ly = midY + ny * 24;

            const text = `${distM} m`;
            ctx.font = '600 12px "Segoe UI", sans-serif';
            const tw = ctx.measureText(text).width + 14;
            const th = 22;

            this.drawRoundedRect(ctx, lx - tw / 2, ly - th / 2, tw, th, 6);
            ctx.fillStyle = '#ffffff';
            ctx.fill();
            ctx.strokeStyle = '#cbd5e1';
            ctx.lineWidth = 1;
            ctx.stroke();

            ctx.fillStyle = '#475569';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(text, lx, ly);
        });

        ctx.restore();
    }

    drawActivePath(ctx) {
        if (!this.activePath || this.activePath.length < 2) return;

        ctx.save();
        ctx.strokeStyle = '#2563eb';
        ctx.lineWidth = 5;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        ctx.beginPath();
        const first = this.toCanvasCoords(this.activePath[0].x, this.activePath[0].y);
        ctx.moveTo(first.x, first.y);
        for (let i = 1; i < this.activePath.length; i++) {
            const p = this.toCanvasCoords(this.activePath[i].x, this.activePath[i].y);
            ctx.lineTo(p.x, p.y);
        }
        ctx.stroke();

        // Draw crisp directional arrows along each non-zero segment
        for (let i = 0; i < this.activePath.length - 1; i++) {
            const p1 = this.toCanvasCoords(this.activePath[i].x, this.activePath[i].y);
            const p2 = this.toCanvasCoords(this.activePath[i + 1].x, this.activePath[i + 1].y);
            const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
            if (dist < 28) continue;

            const midX = (p1.x + p2.x) / 2;
            const midY = (p1.y + p2.y) / 2;
            const angle = Math.atan2(p2.y - p1.y, p2.x - p1.x);

            ctx.save();
            ctx.translate(midX, midY);
            ctx.rotate(angle);
            ctx.fillStyle = '#1d4ed8';
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(10, 0);
            ctx.lineTo(-6, -6);
            ctx.lineTo(-3, 0);
            ctx.lineTo(-6, 6);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
            ctx.restore();
        }

        ctx.restore();
    }

    drawStations(ctx) {
        const startId = this.activePath.length > 0 ? this.normalizeStationId(this.activePath[0].node_id) : null;
        const goalId = this.activePath.length > 1 ? this.normalizeStationId(this.activePath[this.activePath.length - 1].node_id) : null;

        const boxSize = 118;
        const half = boxSize / 2;

        this.stations.forEach(st => {
            const pos = this.toCanvasCoords(st.x_m, st.y_m);
            const isBlocked = this.blockedNodes.has(st.id);
            const isStart = st.id === startId;
            const isGoal = st.id === goalId;

            let borderCol = '#cbd5e1';
            let fillCol = '#ffffff';
            let circleFill = '#e2e8f0';
            let circleText = '#0f172a';
            let tagText = '';
            let tagCol = '';

            if (isBlocked) {
                borderCol = '#dc2626';
                fillCol = '#fef2f2';
                circleFill = '#dc2626';
                circleText = '#ffffff';
                tagText = 'BỊ CHẶN';
                tagCol = '#dc2626';
            } else if (isGoal) {
                borderCol = '#2563eb';
                fillCol = '#eff6ff';
                circleFill = '#2563eb';
                circleText = '#ffffff';
                tagText = 'ĐÍCH ĐẾN';
                tagCol = '#2563eb';
            } else if (isStart) {
                borderCol = '#16a34a';
                fillCol = '#f0fdf4';
                circleFill = '#16a34a';
                circleText = '#ffffff';
                tagText = 'XUẤT PHÁT';
                tagCol = '#16a34a';
            }

            ctx.save();
            this.drawRoundedRect(ctx, pos.x - half, pos.y - half, boxSize, boxSize, 14);
            ctx.fillStyle = fillCol;
            ctx.fill();
            ctx.strokeStyle = borderCol;
            ctx.lineWidth = (isGoal || isStart || isBlocked) ? 2.2 : 1.5;
            ctx.stroke();

            // Center letter circle (A, B, C, D)
            ctx.beginPath();
            ctx.arc(pos.x, pos.y - 10, 24, 0, Math.PI * 2);
            ctx.fillStyle = circleFill;
            ctx.fill();

            ctx.font = '700 22px "Segoe UI", sans-serif';
            ctx.fillStyle = circleText;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(st.code, pos.x, pos.y - 9);

            // Station label
            ctx.font = '600 12px "Segoe UI", sans-serif';
            ctx.fillStyle = '#334155';
            ctx.fillText(st.label, pos.x, pos.y + 26);

            if (tagText) {
                ctx.font = '700 10px "Segoe UI", sans-serif';
                ctx.fillStyle = tagCol;
                ctx.fillText(tagText, pos.x, pos.y + 43);
            }

            ctx.restore();
        });
    }

    drawRobot(ctx) {
        const pos = this.toCanvasCoords(this.robotPos.x, this.robotPos.y);
        // Convert compass heading (0°=North/UP, 90°=East/RIGHT, 180°=South/DOWN, 270°=West/LEFT)
        // to Canvas 2D angle (0 rad = RIGHT, +PI/2 = DOWN, -PI/2 = UP)
        const headingRad = ((this.robotPos.angle || 0) - 90) * Math.PI / 180;

        ctx.save();
        ctx.translate(pos.x, pos.y);
        ctx.rotate(headingRad);

        // Outer ring
        ctx.beginPath();
        ctx.arc(0, 0, 17, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.strokeStyle = '#16a34a';
        ctx.lineWidth = 2.5;
        ctx.stroke();

        // Inner green disc
        ctx.beginPath();
        ctx.arc(0, 0, 13, 0, Math.PI * 2);
        ctx.fillStyle = '#16a34a';
        ctx.fill();

        // Forward-pointing heading arrow (+X in rotated local frame)
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.moveTo(10, 0);
        ctx.lineTo(-5, -6);
        ctx.lineTo(-2, 0);
        ctx.lineTo(-5, 6);
        ctx.closePath();
        ctx.fill();

        ctx.restore();
    }
}
