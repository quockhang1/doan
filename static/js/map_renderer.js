/**
 * Interactive 2D Metric Warehouse Map Canvas Renderer (3m x 3m Yard Space)
 * Real-world physical scaling: Meters to Pixels, Edge Distances, Turn Angles & Robot Direction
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
        this.robotPos = { x: 0.5, y: 0.5, angle: 0 };
        this.targetNodeId = null;

        // Metric Space settings (3.0m x 3.0m yard)
        this.yardWidthM = 3.0;
        this.yardHeightM = 3.0;
        this.paddingPx = 70;

        // Warehouse zones in metric coordinates (meters)
        this.warehouses = [
            { code: 'A', name: 'KHO A (Linh Kiện)', x_m: 0.1, y_m: 2.1, w_m: 0.8, h_m: 0.8, color: 'rgba(56, 189, 248, 0.12)', borderColor: '#38bdf8' },
            { code: 'B', name: 'KHO B (Cơ Khí)', x_m: 2.1, y_m: 2.1, w_m: 0.8, h_m: 0.8, color: 'rgba(59, 130, 246, 0.12)', borderColor: '#3b82f6' },
            { code: 'C', name: 'KHO C (Cảm Biến)', x_m: 2.1, y_m: 0.1, w_m: 0.8, h_m: 0.8, color: 'rgba(34, 197, 94, 0.12)', borderColor: '#22c55e' },
            { code: 'D', name: 'KHO D (Thành Phẩm)', x_m: 0.1, y_m: 0.1, w_m: 0.8, h_m: 0.8, color: 'rgba(168, 85, 247, 0.12)', borderColor: '#a855f7' }
        ];

        this.initResize();
    }

    initResize() {
        this.canvas.width = 820;
        this.canvas.height = 820;
    }

    /**
     * Converts metric coordinates (x_m, y_m) to canvas pixel coordinates (px, py).
     * Y is inverted so Y=0 is bottom (South) and Y=3 is top (North).
     */
    toCanvasCoords(x_m, y_m) {
        const usableW = this.canvas.width - this.paddingPx * 2;
        const usableH = this.canvas.height - this.paddingPx * 2;
        const scaleX = usableW / this.yardWidthM;
        const scaleY = usableH / this.yardHeightM;

        const px = this.paddingPx + x_m * scaleX;
        const py = this.canvas.height - this.paddingPx - y_m * scaleY;
        return { x: px, y: py };
    }

    setGraphData(nodes, edges) {
        this.nodes = nodes || {};
        this.edges = edges || [];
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

    draw() {
        const ctx = this.ctx;
        ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

        // 1. Draw Yard Boundary & Metric Grid
        this.drawMetricGrid(ctx);

        // 2. Draw 4 Warehouse Zones
        this.drawWarehouses(ctx);

        // 3. Draw Road Connections (Edges with Distance labels)
        this.drawEdges(ctx);

        // 4. Draw Active A* Path with Directional Arrows
        this.drawActivePath(ctx);

        // 5. Draw Waypoint Nodes
        this.drawNodes(ctx);

        // 6. Draw Robot Vehicle Marker with Heading Arrow
        this.drawRobot(ctx);

        // 7. Draw Scale Legend Bar
        this.drawScaleBar(ctx);
    }

    drawMetricGrid(ctx) {
        // Grid background
        ctx.fillStyle = '#0b1120';
        ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

        // Yard boundary rect
        const p0 = this.toCanvasCoords(0, 0);
        const pTop = this.toCanvasCoords(this.yardWidthM, this.yardHeightM);
        const yardW = pTop.x - p0.x;
        const yardH = p0.y - pTop.y;

        ctx.strokeStyle = '#1e293b';
        ctx.lineWidth = 2;
        ctx.strokeRect(p0.x, pTop.y, yardW, yardH);

        // Grid lines every 0.5m & 1.0m
        for (let m = 0; m <= this.yardWidthM; m += 0.5) {
            const isMeter = Number.isInteger(m);
            const pt = this.toCanvasCoords(m, 0);

            ctx.strokeStyle = isMeter ? '#334155' : '#1e293b';
            ctx.lineWidth = isMeter ? 1.5 : 0.8;
            ctx.setLineDash(isMeter ? [] : [4, 4]);

            // Vertical line
            ctx.beginPath();
            ctx.moveTo(pt.x, pTop.y);
            ctx.lineTo(pt.x, p0.y);
            ctx.stroke();

            // Label X
            if (isMeter) {
                ctx.fillStyle = '#64748b';
                ctx.font = 'bold 12px Segoe UI, monospace';
                ctx.textAlign = 'center';
                ctx.fillText(`${m}.0m`, pt.x, p0.y + 24);
            }
        }

        for (let m = 0; m <= this.yardHeightM; m += 0.5) {
            const isMeter = Number.isInteger(m);
            const pt = this.toCanvasCoords(0, m);

            ctx.strokeStyle = isMeter ? '#334155' : '#1e293b';
            ctx.lineWidth = isMeter ? 1.5 : 0.8;
            ctx.setLineDash(isMeter ? [] : [4, 4]);

            // Horizontal line
            ctx.beginPath();
            ctx.moveTo(p0.x, pt.y);
            ctx.lineTo(pTop.x, pt.y);
            ctx.stroke();

            // Label Y
            if (isMeter) {
                ctx.fillStyle = '#64748b';
                ctx.font = 'bold 12px Segoe UI, monospace';
                ctx.textAlign = 'right';
                ctx.fillText(`${m}.0m`, p0.x - 12, pt.y + 4);
            }
        }
        ctx.setLineDash([]); // Reset line dash

        // Axis Titles
        ctx.fillStyle = '#94a3b8';
        ctx.font = 'bold 13px Segoe UI';
        ctx.textAlign = 'center';
        ctx.fillText('TRỤC ĐÔNG-TÂY (X: 0m ➔ 3.0m)', this.canvas.width / 2, this.canvas.height - 15);
        
        ctx.save();
        ctx.translate(22, this.canvas.height / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText('TRỤC NAM-BẮC (Y: 0m ➔ 3.0m)', 0, 0);
        ctx.restore();
    }

    drawWarehouses(ctx) {
        this.warehouses.forEach(wh => {
            const pTopLeft = this.toCanvasCoords(wh.x_m, wh.y_m + wh.h_m);
            const pBottomRight = this.toCanvasCoords(wh.x_m + wh.w_m, wh.y_m);
            const w = pBottomRight.x - pTopLeft.x;
            const h = pBottomRight.y - pTopLeft.y;

            // Fill & Border
            ctx.fillStyle = wh.color;
            ctx.strokeStyle = wh.borderColor;
            ctx.lineWidth = 2;
            ctx.fillRect(pTopLeft.x, pTopLeft.y, w, h);
            ctx.strokeRect(pTopLeft.x, pTopLeft.y, w, h);

            // Warehouse Title Tag
            ctx.fillStyle = wh.borderColor;
            ctx.font = 'bold 14px Segoe UI';
            ctx.textAlign = 'center';
            ctx.fillText(wh.name, pTopLeft.x + w / 2, pTopLeft.y + 24);
        });
    }

    drawEdges(ctx) {
        ctx.lineWidth = 5;
        this.edges.forEach(edge => {
            const n1 = this.nodes[edge.from_id];
            const n2 = this.nodes[edge.to_id];
            if (n1 && n2) {
                const p1 = this.toCanvasCoords(n1.x, n1.y);
                const p2 = this.toCanvasCoords(n2.x, n2.y);

                // Edge line
                ctx.strokeStyle = edge.is_blocked ? '#ef4444' : '#1e293b';
                ctx.beginPath();
                ctx.moveTo(p1.x, p1.y);
                ctx.lineTo(p2.x, p2.y);
                ctx.stroke();

                // Draw distance badge on middle of edge (only if length > 0.3m)
                if (edge.distance && edge.distance >= 0.5) {
                    const midX = (p1.x + p2.x) / 2;
                    const midY = (p1.y + p2.y) / 2;

                    ctx.save();
                    ctx.fillStyle = '#0f172a';
                    ctx.strokeStyle = '#38bdf8';
                    ctx.lineWidth = 1;

                    const label = `${edge.distance}m`;
                    ctx.font = 'bold 11px Segoe UI, monospace';
                    const textW = ctx.measureText(label).width;

                    ctx.beginPath();
                    ctx.roundRect(midX - textW / 2 - 5, midY - 10, textW + 10, 20, 4);
                    ctx.fill();
                    ctx.stroke();

                    ctx.fillStyle = '#38bdf8';
                    ctx.textAlign = 'center';
                    ctx.textBaseline = 'middle';
                    ctx.fillText(label, midX, midY);
                    ctx.restore();
                }
            }
        });
    }

    drawActivePath(ctx) {
        if (!this.activePath || this.activePath.length < 2) return;

        ctx.save();
        ctx.strokeStyle = '#00f2fe';
        ctx.lineWidth = 6;
        ctx.shadowColor = '#00f2fe';
        ctx.shadowBlur = 14;

        ctx.beginPath();
        const pStart = this.toCanvasCoords(this.activePath[0].x, this.activePath[0].y);
        ctx.moveTo(pStart.x, pStart.y);

        for (let i = 1; i < this.activePath.length; i++) {
            const pt = this.toCanvasCoords(this.activePath[i].x, this.activePath[i].y);
            ctx.lineTo(pt.x, pt.y);
        }
        ctx.stroke();
        ctx.restore();

        // Draw directional arrows & turn indicators
        for (let i = 0; i < this.activePath.length - 1; i++) {
            const p1 = this.toCanvasCoords(this.activePath[i].x, this.activePath[i].y);
            const p2 = this.toCanvasCoords(this.activePath[i + 1].x, this.activePath[i + 1].y);

            const dx = p2.x - p1.x;
            const dy = p2.y - p1.y;
            const angle = Math.atan2(dy, dx);

            // Midpoint arrow
            const mx = (p1.x + p2.x) / 2;
            const my = (p1.y + p2.y) / 2;

            ctx.save();
            ctx.translate(mx, my);
            ctx.rotate(angle);
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.moveTo(8, 0);
            ctx.lineTo(-6, -6);
            ctx.lineTo(-6, 6);
            ctx.closePath();
            ctx.fill();
            ctx.restore();
        }
    }

    drawNodes(ctx) {
        Object.values(this.nodes).forEach(node => {
            // Skip duplicate primary rack aliases that overlap with Kho main nodes
            if (['WP_RACK_A1', 'WP_RACK_B1', 'WP_RACK_C1', 'WP_RACK_D1'].includes(node.node_id)) {
                return;
            }

            const isBlocked = this.blockedNodes.has(node.node_id);
            const isPathNode = this.activePath.some(p => p.node_id === node.node_id);
            const isSubRack = node.node_id.includes('_RACK_');
            const pt = this.toCanvasCoords(node.x, node.y);

            ctx.beginPath();
            const radius = (node.node_type === 'BASE' || node.node_type === 'RACK_PICKUP' && !isSubRack) ? 10 : (isSubRack ? 5 : 7);
            ctx.arc(pt.x, pt.y, radius, 0, 2 * Math.PI);

            if (isBlocked) {
                ctx.fillStyle = '#ef4444';
                ctx.shadowColor = '#ef4444';
                ctx.shadowBlur = 12;
            } else if (node.node_type === 'BASE') {
                ctx.fillStyle = '#eab308';
                ctx.shadowColor = '#eab308';
                ctx.shadowBlur = 10;
            } else if (node.node_type === 'RACK_PICKUP') {
                ctx.fillStyle = isSubRack ? '#0284c7' : '#38bdf8';
                ctx.shadowColor = '#38bdf8';
                ctx.shadowBlur = isSubRack ? 4 : 10;
            } else if (isPathNode) {
                ctx.fillStyle = '#00f2fe';
            } else {
                ctx.fillStyle = '#64748b';
            }

            ctx.fill();
            ctx.shadowBlur = 0;

            // Draw Node Name & Metric Coordinates
            ctx.fillStyle = isBlocked ? '#fca5a5' : (isPathNode ? '#38bdf8' : (isSubRack ? '#94a3b8' : '#cbd5e1'));
            ctx.font = isSubRack ? '9px Segoe UI' : 'bold 11px Segoe UI';
            ctx.textAlign = 'left';

            const offsetX = isSubRack ? 8 : 13;
            ctx.fillText(node.name, pt.x + offsetX, pt.y - 2);

            ctx.fillStyle = '#64748b';
            ctx.font = isSubRack ? '8px monospace' : '9px monospace';
            ctx.fillText(`(${node.x}m, ${node.y}m)`, pt.x + offsetX, pt.y + (isSubRack ? 8 : 10));
        });
    }

    drawRobot(ctx) {
        const pt = this.toCanvasCoords(this.robotPos.x, this.robotPos.y);

        ctx.save();
        ctx.translate(pt.x, pt.y);

        // Compass heading angle to canvas rotation angle
        // Heading: 0° = North (Up, -Y canvas), 90° = East (+X canvas)
        // Canvas: 0 rad = East (+X), Math.PI/2 = South (+Y)
        // So canvas_angle = (heading - 90) * Math.PI / 180
        const rad = (this.robotPos.angle - 90) * Math.PI / 180;
        ctx.rotate(rad);

        // Robot Chassis (Rectangle 36x26)
        ctx.shadowColor = '#22c55e';
        ctx.shadowBlur = 16;
        ctx.fillStyle = '#15803d';
        ctx.strokeStyle = '#4ade80';
        ctx.lineWidth = 2.5;

        ctx.beginPath();
        ctx.roundRect(-18, -13, 36, 26, 6);
        ctx.fill();
        ctx.stroke();
        ctx.shadowBlur = 0;

        // Front Headlights / Direction Pointer
        ctx.fillStyle = '#fde047';
        ctx.beginPath();
        ctx.arc(14, -7, 3, 0, Math.PI * 2);
        ctx.arc(14, 7, 3, 0, Math.PI * 2);
        ctx.fill();

        // Heading Arrow pointing Forward
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.moveTo(8, 0);
        ctx.lineTo(-4, -5);
        ctx.lineTo(-4, 5);
        ctx.closePath();
        ctx.fill();

        ctx.restore();

        // Label above robot
        ctx.fillStyle = '#4ade80';
        ctx.font = 'bold 11px Segoe UI';
        ctx.textAlign = 'center';
        ctx.fillText(`🤖 XE ROBOT [${this.robotPos.x.toFixed(2)}m, ${this.robotPos.y.toFixed(2)}m]`, pt.x, pt.y - 24);
    }

    drawScaleBar(ctx) {
        // Draw 1-Meter Calibration Scale Bar in bottom-right corner
        const p1 = this.toCanvasCoords(0, 0);
        const p2 = this.toCanvasCoords(1.0, 0);
        const meterLengthPx = p2.x - p1.x;

        const posX = this.canvas.width - meterLengthPx - 30;
        const posY = this.canvas.height - 35;

        ctx.save();
        ctx.strokeStyle = '#f8fafc';
        ctx.lineWidth = 3;

        ctx.beginPath();
        ctx.moveTo(posX, posY);
        ctx.lineTo(posX + meterLengthPx, posY);
        // End caps
        ctx.moveTo(posX, posY - 6); ctx.lineTo(posX, posY + 6);
        ctx.moveTo(posX + meterLengthPx, posY - 6); ctx.lineTo(posX + meterLengthPx, posY + 6);
        ctx.stroke();

        ctx.fillStyle = '#f8fafc';
        ctx.font = 'bold 12px Segoe UI';
        ctx.textAlign = 'center';
        ctx.fillText(`1.0 Mét Chuẩn Ngoài Sân (${Math.round(meterLengthPx)}px)`, posX + meterLengthPx / 2, posY - 10);
        ctx.restore();
    }
}
