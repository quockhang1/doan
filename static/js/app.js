/* Shared Non-Tech Helpers & Plain-Language Translators */

const AppUI = {
    /**
     * Translate any technical waypoint/location code into plain Vietnamese.
     */
    friendlyLocation(code) {
        if (!code) return 'Điểm xuất phát';
        const s = String(code).toUpperCase();
        if (s.includes('KHO_A') || s.includes('RACK_A') || s === 'A') return 'Kho A';
        if (s.includes('KHO_B') || s.includes('RACK_B') || s === 'B') return 'Kho B';
        if (s.includes('KHO_C') || s.includes('RACK_C') || s === 'C') return 'Kho C';
        if (s.includes('KHO_D') || s.includes('RACK_D') || s === 'D') return 'Kho D';
        if (s.includes('BASE')) return 'Điểm xuất phát (Kho D)';
        return String(code);
    },

    /**
     * Translate backend mission/robot status codes into friendly Vietnamese.
     */
    friendlyStatus(status) {
        const s = String(status || 'IDLE').toUpperCase();
        const map = {
            'IDLE': { text: 'Đang sẵn sàng', dot: 'ready' },
            'STOPPED': { text: 'Đang sẵn sàng', dot: 'ready' },
            'PLANNING': { text: 'Đang tìm đường đi phù hợp', dot: 'busy' },
            'NAVIGATING': { text: 'Đang di chuyển trong kho', dot: 'busy' },
            'NAVIGATING_TO_PICKUP': { text: 'Đang đi tới kệ lấy hàng', dot: 'busy' },
            'MOVING': { text: 'Đang di chuyển', dot: 'busy' },
            'FORWARD': { text: 'Đang chạy thẳng', dot: 'busy' },
            'BACKWARD': { text: 'Đang lùi lại', dot: 'busy' },
            'LEFT': { text: 'Đang rẽ trái', dot: 'busy' },
            'RIGHT': { text: 'Đang rẽ phải', dot: 'busy' },
            'PICKING': { text: 'Đang lấy hàng', dot: 'busy' },
            'PICKING_UP': { text: 'Đang gắp hàng lên xe', dot: 'busy' },
            'RETURNING': { text: 'Đang mang hàng quay về', dot: 'busy' },
            'COMPLETED': { text: 'Đã hoàn thành', dot: 'ready' },
            'CANCELLED': { text: 'Đã hủy yêu cầu', dot: 'ready' },
            'EMERGENCY_STOP': { text: 'Đã dừng khẩn cấp', dot: 'stopped' },
            'ERROR': { text: 'Cần kiểm tra lại', dot: 'stopped' }
        };
        return map[s] || { text: 'Đang hoạt động', dot: 'busy' };
    },

    /**
     * Strip technical jargon (CH0..CH2, PCA9685, WP_*, degrees/ticks, emojis clutter) from messages.
     */
    cleanMessage(raw) {
        if (!raw) return 'Đã thực hiện xong.';
        let msg = String(raw);
        msg = msg.replace(/WP_KHO_([A-D])/gi, 'Kho $1');
        msg = msg.replace(/WP_RACK_([A-D])\d*/gi, 'Kho $1');
        msg = msg.replace(/WP_BASE/gi, 'Điểm xuất phát');
        msg = msg.replace(/\(CH0\.\.CH2\)/gi, '');
        msg = msg.replace(/\(Camera\/OpenAI\)/gi, '');
        msg = msg.replace(/PCA9685/gi, 'cánh tay');
        msg = msg.replace(/3 servo/gi, 'cánh tay robot');
        msg = msg.replace(/về 0°/gi, 'về vị trí nghỉ');
        msg = msg.replace(/\*\*(.*?)\*\*/g, '$1');
        msg = msg.replace(/\*(.*?)\*/g, '$1');
        msg = msg.replace(/`([^`]+)`/g, '$1');
        msg = msg.replace(/\s{2,}/g, ' ').trim();
        return msg;
    },

    /**
     * Format timestamp into friendly Vietnamese date/time.
     */
    formatTime(ts) {
        if (!ts) return 'Vừa xong';
        const d = new Date(String(ts).replace(' ', 'T'));
        if (isNaN(d.getTime())) return String(ts);
        return d.toLocaleString('vi-VN', {
            hour: '2-digit',
            minute: '2-digit',
            day: '2-digit',
            month: '2-digit'
        });
    },

    /**
     * Plain-text toast notification for non-tech users (single toast, never spams/stacks).
     */
    _toastTimer: null,
    notify(message, type = 'info') {
        const stack = document.getElementById('toast-stack');
        if (!stack) return;
        const clean = this.cleanMessage(message);

        if (this._toastTimer) {
            clearTimeout(this._toastTimer);
            this._toastTimer = null;
        }

        // Replace existing toast so notifications never stack or spam the screen
        stack.innerHTML = '';
        const el = document.createElement('div');
        el.className = `toast ${type}`;
        el.textContent = clean;
        stack.appendChild(el);

        this._toastTimer = setTimeout(() => {
            el.style.opacity = '0';
            el.style.transition = 'opacity 0.25s ease';
            setTimeout(() => {
                if (el.parentNode) el.remove();
            }, 260);
        }, 2600);
    },

    /**
     * Safe JSON fetch wrapper with plain-language error handling.
     */
    async request(url, options = {}) {
        const res = await fetch(url, options);
        let data = {};
        try {
            data = await res.json();
        } catch (e) {
            data = {};
        }
        if (!res.ok) {
            throw new Error(this.cleanMessage(data.message || data.error || 'Không thể thực hiện yêu cầu lúc này.'));
        }
        return data;
    },

    /**
     * Refresh sidebar robot status badge in plain language.
     */
    async refreshGlobalStatus() {
        try {
            const res = await fetch('/api/missions/active');
            if (!res.ok) return;
            const payload = await res.json();
            const telemetry = payload.data && payload.data.telemetry ? payload.data.telemetry : {};
            const info = this.friendlyStatus(telemetry.status);
            const loc = this.friendlyLocation(telemetry.current_node_id || telemetry.current_node);

            const dot = document.getElementById('global-status-dot');
            const text = document.getElementById('global-status-text');
            const sub = document.getElementById('global-status-sub');
            if (dot) {
                dot.className = 'status-dot' + (info.dot === 'busy' ? ' busy' : info.dot === 'stopped' ? ' stopped' : '');
            }
            if (text) text.textContent = info.text;
            if (sub) sub.textContent = `Vị trí hiện tại: ${loc}`;
        } catch (e) {
            // Silent retry on next poll
        }
    }
};

function toggleMobileMenu(forceClose = false) {
    const sb = document.getElementById('sidebar');
    const ov = document.getElementById('sidebar-overlay');
    if (!sb || !ov) return;
    if (forceClose) {
        sb.classList.remove('open');
        ov.classList.remove('open');
    } else {
        sb.classList.toggle('open');
        ov.classList.toggle('open');
    }
}

async function emergencyStopAll() {
    try {
        if (typeof driveStop === 'function') driveStop();
        if (typeof armJogStop === 'function') armJogStop();
        if (typeof setAutoGripButtonUI === 'function') setAutoGripButtonUI(false);
        await fetch('/api/kinematics/emergency_stop', { method: 'POST' });
        await fetch('/api/arm/auto_grip_stop', { method: 'POST' });
        await fetch('/control?cmd=stop&speed=0');
        await fetch('/api/arm/stop', { method: 'POST' });
        AppUI.notify('Đã dừng toàn bộ hoạt động của robot để đảm bảo an toàn.', 'warning');
        AppUI.refreshGlobalStatus();
    } catch (e) {
        AppUI.notify('Không thể gửi lệnh dừng lúc này, vui lòng thử lại.', 'error');
    }
}

document.addEventListener('DOMContentLoaded', () => {
    AppUI.refreshGlobalStatus();
    setInterval(() => AppUI.refreshGlobalStatus(), 3500);
});
