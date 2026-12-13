/**
 * Realistic Top-Down Mini Warehouse Floor Plan Renderer (Kho A, B, C, D)
 * Architectural warehouse walls, marked AGV driving lanes, shelving bays, and top-down 4-wheel robot.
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
        this.robotPos = { x: 0.24, y: 0.26, angle: 0 };
        this.onStationClick = null;

        this.yardWidthM = 1.2;
        this.yardHeightM = 1.2;
        this.paddingPx = 38;

        this.stations = [
            { id: 'WP_KHO_A', code: 'A', label: 'Kho A', x_m: 0.24, y_m: 0.92 },
            { id: 'WP_KHO_B', code: 'B', label: 'Kho B', x_m: 0.88, y_m: 0.96 },
            { id: 'WP_KHO_C', code: 'C', label: 'Kho C', x_m: 0.94, y_m: 0.28 },
            { id: 'WP_KHO_D', code: 'D', label: 'Kho D', x_m: 0.24, y_m: 0.26 }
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
                if (Math.hypot(cx - pos.x, cy - pos.y) <= 68) {
                    this.onStationClick(st.id, st.code);
                    break;
                }
            }
        });
    }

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

        this.drawWarehouseFloor(ctx);
        this.drawDrivingLanes(ctx);
        this.drawActivePath(ctx);
        this.drawStorageZones(ctx);
        this.drawRobotVehicle(ctx);
    }

    drawWarehouseFloor(ctx) {
        // Outer canvas margin
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

        const p0 = this.toCanvasCoords(0, 0);
        const pTop = this.toCanvasCoords(this.yardWidthM, this.yardHeightM);
        const yardW = pTop.x - p0.x;
        const yardH = p0.y - pTop.y;

        // Concrete warehouse floor fill
        ctx.save();
        this.drawRoundedRect(ctx, p0.x, pTop.y, yardW, yardH, 16);
        ctx.fillStyle = '#f1f5f9';
        ctx.fill();

        // Subtle concrete tile joints (0.2m tiles on 1.2m compact floor)
        ctx.clip();
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
        ctx.lineWidth = 1;
        for (let m = 0.2; m < this.yardWidthM; m += 0.2) {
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
        ctx.restore();

        // Architectural outer walls
        ctx.save();
        this.drawRoundedRect(ctx, p0.x, pTop.y, yardW, yardH, 16);
        ctx.strokeStyle = '#334155';
        ctx.lineWidth = 6;
        ctx.stroke();

        // Warehouse entrance door opening on bottom wall
        const doorW = 110;
        const doorX = p0.x + yardW * 0.5 - doorW / 2;
        ctx.fillStyle = '#f1f5f9';
        ctx.fillRect(doorX, p0.y - 5, doorW, 10);
        ctx.strokeStyle = '#64748b';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(doorX, p0.y);
        ctx.lineTo(doorX + doorW, p0.y);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = '600 11px "Inter", "Segoe UI", sans-serif';
        ctx.fillStyle = '#64748b';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText('Cửa kho', doorX + doorW / 2, p0.y + 8);
        ctx.restore();
    }

    drawDrivingLanes(ctx) {
        const pairs = [
            [this.stations[0], this.stations[1]], // A - B
            [this.stations[1], this.stations[2]], // B - C
            [this.stations[2], this.stations[3]], // C - D
            [this.stations[3], this.stations[0]]  // D - A
        ];

        ctx.save();
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        // 1. Wide painted warehouse aisle base
        ctx.strokeStyle = '#e2e8f0';
        ctx.lineWidth = 42;
        pairs.forEach(([s1, s2]) => {
            const p1 = this.toCanvasCoords(s1.x_m, s1.y_m);
            const p2 = this.toCanvasCoords(s2.x_m, s2.y_m);
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();
        });

        // 2. Subtle asphalt/lane inner surface
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 34;
        pairs.forEach(([s1, s2]) => {
            const p1 = this.toCanvasCoords(s1.x_m, s1.y_m);
            const p2 = this.toCanvasCoords(s2.x_m, s2.y_m);
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();
        });

        // 3. Warehouse safety dashed centerline
        ctx.strokeStyle = '#cbd5e1';
        ctx.lineWidth = 2;
        ctx.setLineDash([8, 8]);
        pairs.forEach(([s1, s2]) => {
            const p1 = this.toCanvasCoords(s1.x_m, s1.y_m);
            const p2 = this.toCanvasCoords(s2.x_m, s2.y_m);
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();
        });
        ctx.setLineDash([]);

        // 4. Clean compact distance labels (in cm) outside each lane
        const centerX = this.canvas.width / 2;
        const centerY = this.canvas.height / 2;
        pairs.forEach(([s1, s2]) => {
            const p1 = this.toCanvasCoords(s1.x_m, s1.y_m);
            const p2 = this.toCanvasCoords(s2.x_m, s2.y_m);
            const distCm = Math.round(Math.hypot(s2.x_m - s1.x_m, s2.y_m - s1.y_m) * 100);

            const midX = (p1.x + p2.x) / 2;
            const midY = (p1.y + p2.y) / 2;
            const dx = p2.x - p1.x;
            const dy = p2.y - p1.y;
            const len = Math.hypot(dx, dy) || 1;
            let nx = -dy / len;
            let ny = dx / len;
            if ((midX + nx * 28 - centerX) ** 2 + (midY + ny * 28 - centerY) ** 2 <
                (midX - nx * 28 - centerX) ** 2 + (midY - ny * 28 - centerY) ** 2) {
                nx = -nx;
                ny = -ny;
            }
            const lx = midX + nx * 32;
            const ly = midY + ny * 32;

            ctx.font = '600 12px "Inter", "Segoe UI", sans-serif';
            ctx.fillStyle = '#64748b';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(`${distCm} cm`, lx, ly);
        });

        ctx.restore();
    }

    drawActivePath(ctx) {
        if (!this.activePath || this.activePath.length < 2) return;

        ctx.save();
        // Soft blue glow under path
        ctx.strokeStyle = 'rgba(0, 102, 204, 0.18)';
        ctx.lineWidth = 14;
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

        // Main blue route line
        ctx.strokeStyle = '#0066cc';
        ctx.lineWidth = 5;
        ctx.stroke();

        // Directional chevrons
        for (let i = 0; i < this.activePath.length - 1; i++) {
            const p1 = this.toCanvasCoords(this.activePath[i].x, this.activePath[i].y);
            const p2 = this.toCanvasCoords(this.activePath[i + 1].x, this.activePath[i + 1].y);
            const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
            if (dist < 40) continue;

            const midX = (p1.x + p2.x) / 2;
            const midY = (p1.y + p2.y) / 2;
            const angle = Math.atan2(p2.y - p1.y, p2.x - p1.x);

            ctx.save();
            ctx.translate(midX, midY);
            ctx.rotate(angle);
            ctx.fillStyle = '#0066cc';
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(11, 0);
            ctx.lineTo(-7, -7);
            ctx.lineTo(-3, 0);
            ctx.lineTo(-7, 7);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
            ctx.restore();
        }
        ctx.restore();
    }

    drawStorageZones(ctx) {
        const startId = this.activePath.length > 0 ? this.normalizeStationId(this.activePath[0].node_id) : null;
        const goalId = this.activePath.length > 1 ? this.normalizeStationId(this.activePath[this.activePath.length - 1].node_id) : null;

        const w = 128;
        const h = 104;

        this.stations.forEach(st => {
            const pos = this.toCanvasCoords(st.x_m, st.y_m);
            const isStart = st.id === startId;
            const isGoal = st.id === goalId;

            let borderCol = '#94a3b8';
            let fillCol = '#ffffff';
            let headerCol = '#334155';
            let badgeText = '';

            if (isGoal) {
                borderCol = '#0066cc';
                fillCol = '#eff6ff';
                headerCol = '#0066cc';
                badgeText = 'Điểm đến';
            } else if (isStart) {
                borderCol = '#059669';
                fillCol = '#ecfdf5';
                headerCol = '#059669';
                badgeText = 'Xuất phát';
            }

            ctx.save();
            // Subtle drop shadow
            ctx.shadowColor = 'rgba(15, 23, 42, 0.10)';
            ctx.shadowBlur = 10;
            ctx.shadowOffsetY = 3;

            this.drawRoundedRect(ctx, pos.x - w / 2, pos.y - h / 2, w, h, 12);
            ctx.fillStyle = fillCol;
            ctx.fill();

            ctx.shadowColor = 'transparent';
            ctx.strokeStyle = borderCol;
            ctx.lineWidth = (isStart || isGoal) ? 2.5 : 1.5;
            ctx.stroke();

            // Realistic top-down storage shelves/pallets illustration at top of bay
            const shelfY = pos.y - h / 2 + 12;
            const shelfW = 28;
            const shelfH = 22;
            const startX = pos.x - (shelfW * 3 + 12) / 2;
            for (let i = 0; i < 3; i++) {
                const sx = startX + i * (shelfW + 6);
                this.drawRoundedRect(ctx, sx, shelfY, shelfW, shelfH, 4);
                ctx.fillStyle = '#fde68a';
                ctx.fill();
                ctx.strokeStyle = '#d97706';
                ctx.lineWidth = 1.2;
                ctx.stroke();

                // Cross slat on cardboard box / pallet
                ctx.beginPath();
                ctx.moveTo(sx + 4, shelfY + shelfH / 2);
                ctx.lineTo(sx + shelfW - 4, shelfY + shelfH / 2);
                ctx.strokeStyle = 'rgba(180, 83, 9, 0.35)';
                ctx.stroke();
            }

            // Warehouse zone title ("Kho A", "Kho B", ...)
            ctx.font = '700 17px "Plus Jakarta Sans", "Inter", sans-serif';
            ctx.fillStyle = headerCol;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(st.label, pos.x, pos.y + 12);

            // Optional clean role tag
            if (badgeText) {
                ctx.font = '600 11.5px "Inter", "Segoe UI", sans-serif';
                ctx.fillStyle = headerCol;
                ctx.fillText(badgeText, pos.x, pos.y + 33);
            }

            ctx.restore();
        });
    }

    drawRobotVehicle(ctx) {
        const pos = this.toCanvasCoords(this.robotPos.x, this.robotPos.y);
        const headingRad = ((this.robotPos.angle || 0) - 90) * Math.PI / 180;

        ctx.save();
        ctx.translate(pos.x, pos.y);
        ctx.rotate(headingRad);

        // Soft vehicle shadow
        ctx.shadowColor = 'rgba(15, 23, 42, 0.25)';
        ctx.shadowBlur = 8;
        ctx.shadowOffsetY = 2;

        // 4 rubber wheels
        ctx.fillStyle = '#0f172a';
        this.drawRoundedRect(ctx, -16, -20, 11, 5, 2); ctx.fill();
        this.drawRoundedRect(ctx, 5, -20, 11, 5, 2); ctx.fill();
        this.drawRoundedRect(ctx, -16, 15, 11, 5, 2); ctx.fill();
        this.drawRoundedRect(ctx, 5, 15, 11, 5, 2); ctx.fill();

        // Robot body chassis
        this.drawRoundedRect(ctx, -20, -15, 40, 30, 7);
        ctx.fillStyle = '#0f172a';
        ctx.fill();
        ctx.shadowColor = 'transparent';
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();

        // Front directional LED bumper (+X is forward)
        this.drawRoundedRect(ctx, 13, -10, 5, 20, 2);
        ctx.fillStyle = '#10b981';
        ctx.fill();

        // Forward arrow indicator on roof
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.moveTo(6, 0);
        ctx.lineTo(-4, -5);
        ctx.lineTo(-2, 0);
        ctx.lineTo(-4, 5);
        ctx.closePath();
        ctx.fill();

        ctx.restore();
    }
}
