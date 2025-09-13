"""
Enhanced Styling System
Modern, accessible, and visually appealing CSS for the AI learning platform
"""

COLORS = {
    # Primary Brand Colors
    'primary': '#6366f1',  # Modern Indigo
    'primary_hover': '#4f46e5',
    'primary_light': '#a5b4fc',
    'primary_dark': '#3730a3',
    
    # Secondary Colors
    'secondary': '#8b5cf6',  # Vivid Purple
    'secondary_hover': '#7c3aed',
    'secondary_light': '#c4b5fd',
    
    # Accent Colors
    'accent': '#14b8a6',  # Teal
    'accent_hover': '#0d9488',
    'accent_light': '#5eead4',
    
    # Status Colors
    'success': '#10b981',  # Emerald
    'success_light': '#86efac',
    'warning': '#f59e0b',  # Amber
    'warning_light': '#fcd34d',
    'error': '#ef4444',  # Red
    'error_light': '#fca5a5',
    'info': '#3b82f6',  # Blue
    'info_light': '#93c5fd',
    
    # Background Colors
    'background': '#f8fafc',  # Softest Gray
    'background_alt': '#f1f5f9',  # Slightly Darker
    'surface': '#ffffff',  # Pure White
    'surface_elevated': '#fefefe',  # Slightly Off-White
    'surface_dark': '#0f172a',  # Dark Mode Background
    'surface_card': '#ffffff',
    
    # Text Colors
    'text_primary': '#0f172a',  # Slate 900
    'text_secondary': '#475569',  # Slate 600
    'text_tertiary': '#64748b',  # Slate 500
    'text_light': '#f8fafc',  # Light text for dark backgrounds
    'text_muted': '#94a3b8',  # Slate 400
    
    # Border Colors
    'border': '#e2e8f0',  # Slate 200
    'border_light': '#f1f5f9',  # Lighter border
    'border_focus': '#6366f1',  # Focus border
    
    # Gradients
    'gradient_primary': 'linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #14b8a6 100%)',
    'gradient_secondary': 'linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%)',
    'gradient_accent': 'linear-gradient(135deg, #14b8a6 0%, #06b6d4 100%)',
    'gradient_surface': 'linear-gradient(145deg, #ffffff 0%, #f8fafc 100%)',
    'gradient_dark': 'linear-gradient(145deg, #1e293b 0%, #0f172a 100%)',
    
    # Shadows
    'shadow_sm': '0 1px 3px rgba(0, 0, 0, 0.05)',
    'shadow': '0 4px 12px rgba(0, 0, 0, 0.08)',
    'shadow_md': '0 8px 25px rgba(0, 0, 0, 0.12)',
    'shadow_lg': '0 20px 50px rgba(0, 0, 0, 0.15)',
    'shadow_xl': '0 25px 60px rgba(0, 0, 0, 0.2)',
    'shadow_glow': '0 0 40px rgba(99, 102, 241, 0.3)',
    'shadow_color': '0 8px 30px rgba(99, 102, 241, 0.15)',
}

FONTS = {
    'primary': '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
    'heading': '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
    'mono': '"JetBrains Mono", "SF Mono", "Monaco", "Consolas", monospace',
    'display': '"Cal Sans", "Inter", sans-serif'
}

ANIMATIONS = {
    'duration_fast': '0.15s',
    'duration_normal': '0.3s',
    'duration_slow': '0.5s',
    'easing_smooth': 'cubic-bezier(0.4, 0, 0.2, 1)',
    'easing_bounce': 'cubic-bezier(0.68, -0.55, 0.265, 1.55)',
    'easing_spring': 'cubic-bezier(0.34, 1.56, 0.64, 1)'
}

def get_custom_css():
    """Generate enhanced custom CSS for the application"""
    return f"""
    /* ===== CSS VARIABLES ===== */
    :root {{
        /* Colors */
        --primary: {COLORS['primary']};
        --primary-hover: {COLORS['primary_hover']};
        --primary-light: {COLORS['primary_light']};
        --primary-dark: {COLORS['primary_dark']};
        --secondary: {COLORS['secondary']};
        --accent: {COLORS['accent']};
        --success: {COLORS['success']};
        --warning: {COLORS['warning']};
        --error: {COLORS['error']};
        --info: {COLORS['info']};
        
        /* Backgrounds */
        --background: {COLORS['background']};
        --background-alt: {COLORS['background_alt']};
        --surface: {COLORS['surface']};
        --surface-elevated: {COLORS['surface_elevated']};
        --surface-card: {COLORS['surface_card']};
        
        /* Text */
        --text-primary: {COLORS['text_primary']};
        --text-secondary: {COLORS['text_secondary']};
        --text-tertiary: {COLORS['text_tertiary']};
        --text-muted: {COLORS['text_muted']};
        --text-light: {COLORS['text_light']};
        
        /* Borders */
        --border: {COLORS['border']};
        --border-light: {COLORS['border_light']};
        --border-focus: {COLORS['border_focus']};
        
        /* Shadows */
        --shadow-sm: {COLORS['shadow_sm']};
        --shadow: {COLORS['shadow']};
        --shadow-md: {COLORS['shadow_md']};
        --shadow-lg: {COLORS['shadow_lg']};
        --shadow-xl: {COLORS['shadow_xl']};
        --shadow-glow: {COLORS['shadow_glow']};
        --shadow-color: {COLORS['shadow_color']};
        
        /* Gradients */
        --gradient-primary: {COLORS['gradient_primary']};
        --gradient-secondary: {COLORS['gradient_secondary']};
        --gradient-accent: {COLORS['gradient_accent']};
        --gradient-surface: {COLORS['gradient_surface']};
        
        /* Fonts */
        --font-primary: {FONTS['primary']};
        --font-heading: {FONTS['heading']};
        --font-mono: {FONTS['mono']};
        --font-display: {FONTS['display']};
        
        /* Animation */
        --duration-fast: {ANIMATIONS['duration_fast']};
        --duration-normal: {ANIMATIONS['duration_normal']};
        --duration-slow: {ANIMATIONS['duration_slow']};
        --easing-smooth: {ANIMATIONS['easing_smooth']};
        --easing-bounce: {ANIMATIONS['easing_bounce']};
        --easing-spring: {ANIMATIONS['easing_spring']};
        
        /* Spacing */
        --spacing-xs: 0.25rem;
        --spacing-sm: 0.5rem;
        --spacing-md: 1rem;
        --spacing-lg: 1.5rem;
        --spacing-xl: 2rem;
        --spacing-2xl: 3rem;
        
        /* Border Radius */
        --radius-sm: 6px;
        --radius: 10px;
        --radius-md: 12px;
        --radius-lg: 16px;
        --radius-xl: 20px;
        --radius-full: 9999px;
    }}

    /* ===== BASE STYLES ===== */
    * {{
        box-sizing: border-box;
        margin: 0;
        padding: 0;
    }}

    html, body {{
        font-family: var(--font-primary);
        background: var(--background);
        color: var(--text-primary);
        line-height: 1.6;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
        overflow-x: hidden;
    }}

    /* ===== LAYOUT COMPONENTS ===== */
    .main-container {{
        min-height: 100vh;
        background: linear-gradient(145deg, #f8fafc 0%, #e2e8f0 100%);
        display: flex;
        position: relative;
    }}

    .sidebar-col {{
        width: 280px;
        height: 100vh;
        position: sticky;
        top: 0;
        z-index: 1000;
        flex-shrink: 0;
    }}

    .content-col {{
        flex: 1;
        overflow-y: auto;
        max-height: 100vh;
        background: var(--background);
    }}

    .main-content {{
        padding: var(--spacing-2xl);
        min-height: 100vh;
        position: relative;
    }}

    /* ===== SIDEBAR STYLES ===== */
    .sidebar {{
        background: var(--gradient-primary);
        height: 100vh;
        box-shadow: var(--shadow-lg);
        position: relative;
        overflow: hidden;
    }}

    .sidebar::before {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(145deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%);
        pointer-events: none;
    }}

    .sidebar-header {{
        padding: var(--spacing-xl);
        color: var(--text-light);
        border-bottom: 1px solid rgba(255,255,255,0.1);
        backdrop-filter: blur(10px);
        position: relative;
        z-index: 2;
    }}

    .sidebar-nav {{
        padding: var(--spacing-lg) 0;
        position: relative;
        z-index: 2;
    }}

    .nav-item {{
        margin: var(--spacing-sm) var(--spacing-md);
        position: relative;
    }}

    .nav-link {{
        display: flex;
        align-items: center;
        padding: var(--spacing-md) var(--spacing-lg);
        color: rgba(255,255,255,0.9);
        text-decoration: none;
        border-radius: var(--radius-md);
        transition: all var(--duration-normal) var(--easing-smooth);
        position: relative;
        overflow: hidden;
        font-weight: 500;
        backdrop-filter: blur(10px);
    }}

    .nav-link::before {{
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: rgba(255,255,255,0.1);
        transition: left var(--duration-normal) var(--easing-smooth);
    }}

    .nav-link:hover {{
        background: rgba(255,255,255,0.15);
        transform: translateX(8px);
        color: white;
        box-shadow: var(--shadow-md);
    }}

    .nav-link:hover::before {{
        left: 0;
    }}

    .nav-link.active {{
        background: rgba(255,255,255,0.2);
        color: white;
        font-weight: 600;
        box-shadow: var(--shadow);
        border: 1px solid rgba(255,255,255,0.3);
    }}

    .nav-icon {{
        margin-right: var(--spacing-md);
        font-size: 1.25rem;
        transition: transform var(--duration-normal) var(--easing-bounce);
        min-width: 20px;
    }}

    .nav-link:hover .nav-icon {{
        transform: scale(1.1) rotate(5deg);
    }}

    .nav-link.active .nav-icon {{
        transform: scale(1.15);
    }}

    /* ===== CARD COMPONENTS ===== */
    .dashboard-card {{
        background: var(--surface-card);
        border-radius: var(--radius-lg);
        border: 1px solid var(--border);
        box-shadow: var(--shadow);
        padding: var(--spacing-xl);
        margin-bottom: var(--spacing-xl);
        transition: all var(--duration-normal) var(--easing-smooth);
        position: relative;
        overflow: hidden;
    }}

    .dashboard-card::before {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: var(--gradient-primary);
        transform: scaleX(0);
        transform-origin: left;
        transition: transform var(--duration-normal) var(--easing-smooth);
    }}

    .dashboard-card:hover {{
        transform: translateY(-4px);
        box-shadow: var(--shadow-lg);
        border-color: var(--primary-light);
    }}

    .dashboard-card:hover::before {{
        transform: scaleX(1);
    }}

    .card-header {{
        font-family: var(--font-heading);
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: var(--spacing-lg);
        position: relative;
    }}

    .card-header::after {{
        content: '';
        position: absolute;
        bottom: -8px;
        left: 0;
        width: 40px;
        height: 3px;
        background: var(--gradient-primary);
        border-radius: var(--radius-full);
    }}

    /* ===== ENHANCED BUTTONS ===== */
    .btn {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: var(--spacing-md) var(--spacing-xl);
        border-radius: var(--radius);
        font-weight: 600;
        font-size: 0.95rem;
        text-decoration: none;
        border: none;
        cursor: pointer;
        transition: all var(--duration-normal) var(--easing-smooth);
        position: relative;
        overflow: hidden;
        min-height: 44px;
    }}

    .btn::before {{
        content: '';
        position: absolute;
        top: 50%;
        left: 50%;
        width: 0;
        height: 0;
        background: rgba(255,255,255,0.2);
        border-radius: 50%;
        transition: all var(--duration-normal) var(--easing-smooth);
        transform: translate(-50%, -50%);
    }}

    .btn:hover::before {{
        width: 300px;
        height: 300px;
    }}

    .btn-primary {{
        background: var(--gradient-primary);
        color: var(--text-light);
        box-shadow: var(--shadow-color);
    }}

    .btn-primary:hover {{
        transform: translateY(-2px);
        box-shadow: var(--shadow-lg);
    }}

    .btn-secondary {{
        background: var(--surface);
        border: 2px solid var(--border);
        color: var(--text-primary);
    }}

    .btn-secondary:hover {{
        border-color: var(--primary);
        color: var(--primary);
        transform: translateY(-2px);
        box-shadow: var(--shadow);
    }}

    .btn-success {{
        background: linear-gradient(135deg, var(--success) 0%, #059669 100%);
        color: var(--text-light);
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
    }}

    .btn-warning {{
        background: linear-gradient(135deg, var(--warning) 0%, #d97706 100%);
        color: var(--text-light);
        box-shadow: 0 4px 15px rgba(245, 158, 11, 0.3);
    }}

    .btn-error {{
        background: linear-gradient(135deg, var(--error) 0%, #dc2626 100%);
        color: var(--text-light);
        box-shadow: 0 4px 15px rgba(239, 68, 68, 0.3);
    }}

    /* ===== FORM COMPONENTS ===== */
    .form-group {{
        margin-bottom: var(--spacing-xl);
    }}

    .form-label {{
        display: block;
        font-size: 0.9rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: var(--spacing-sm);
    }}

    .form-input {{
        width: 100%;
        padding: var(--spacing-md) var(--spacing-lg);
        border: 2px solid var(--border);
        border-radius: var(--radius);
        font-size: 1rem;
        color: var(--text-primary);
        background: var(--surface);
        transition: all var(--duration-normal) var(--easing-smooth);
        position: relative;
    }}

    .form-input:focus {{
        outline: none;
        border-color: var(--primary);
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.1);
        transform: translateY(-1px);
    }}

    .form-input:hover {{
        border-color: var(--primary-light);
    }}

    .form-input::placeholder {{
        color: var(--text-muted);
    }}

    /* ===== COURSE COMPONENTS ===== */
    .course-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
        gap: var(--spacing-xl);
        margin-bottom: var(--spacing-2xl);
    }}

    .course-card {{
        background: var(--gradient-surface);
        border-radius: var(--radius-lg);
        border: 1px solid var(--border);
        padding: var(--spacing-xl);
        transition: all var(--duration-normal) var(--easing-smooth);
        position: relative;
        overflow: hidden;
    }}

    .course-card::before {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: var(--gradient-primary);
        transform: scaleX(0);
        transform-origin: center;
        transition: transform var(--duration-slow) var(--easing-spring);
    }}

    .course-card:hover {{
        transform: translateY(-8px) scale(1.02);
        box-shadow: var(--shadow-xl);
        border-color: var(--primary-light);
    }}

    .course-card:hover::before {{
        transform: scaleX(1);
    }}

    .chapter-card {{
        background: var(--surface);
        border-radius: var(--radius-md);
        border: 1px solid var(--border);
        padding: var(--spacing-lg);
        transition: all var(--duration-normal) var(--easing-smooth);
        position: relative;
    }}

    .chapter-card:hover {{
        transform: translateY(-2px);
        box-shadow: var(--shadow-md);
        border-color: var(--primary-light);
    }}

    .chapter-card.locked {{
        opacity: 0.6;
        background: var(--background-alt);
    }}

    .chapter-card.locked:hover {{
        transform: none;
        box-shadow: var(--shadow);
    }}

    /* ===== QUIZ COMPONENTS ===== */
    .quiz-container {{
        max-width: 800px;
        margin: 0 auto;
    }}

    .question-card {{
        background: var(--surface);
        border-radius: var(--radius-lg);
        border: 1px solid var(--border);
        padding: var(--spacing-2xl);
        box-shadow: var(--shadow);
        position: relative;
        overflow: hidden;
    }}

    .question-card::before {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: var(--gradient-accent);
    }}

    .answer-option {{
        margin-bottom: var(--spacing-md);
    }}

    .answer-option label {{
        display: block;
        padding: var(--spacing-lg);
        border: 2px solid var(--border);
        border-radius: var(--radius);
        background: var(--surface);
        cursor: pointer;
        transition: all var(--duration-normal) var(--easing-smooth);
        position: relative;
        overflow: hidden;
    }}

    .answer-option label::before {{
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: rgba(99, 102, 241, 0.05);
        transition: left var(--duration-normal) var(--easing-smooth);
    }}

    .answer-option label:hover {{
        border-color: var(--primary);
        transform: translateY(-2px);
        box-shadow: var(--shadow);
    }}

    .answer-option label:hover::before {{
        left: 0;
    }}

    .answer-option input:checked + label {{
        background: rgba(99, 102, 241, 0.1);
        border-color: var(--primary);
        color: var(--primary);
        font-weight: 600;
    }}

    /* ===== PROGRESS COMPONENTS ===== */
    .progress {{
        background: var(--background-alt);
        border-radius: var(--radius-full);
        overflow: hidden;
        position: relative;
        height: 8px;
    }}

    .progress-bar {{
        background: var(--gradient-primary);
        border-radius: var(--radius-full);
        transition: width var(--duration-slow) var(--easing-smooth);
        position: relative;
        overflow: hidden;
    }}

    .progress-bar::after {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.4), transparent);
        animation: shimmer 2s infinite;
    }}

    @keyframes shimmer {{
        0% {{ transform: translateX(-100%); }}
        100% {{ transform: translateX(100%); }}
    }}

    /* ===== NOTIFICATION COMPONENTS ===== */
    .notification-panel {{
        background: var(--surface);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-lg);
        max-height: 80vh;
        overflow-y: auto;
    }}

    .notification-item {{
        padding: var(--spacing-lg);
        border-bottom: 1px solid var(--border-light);
        transition: background var(--duration-fast) var(--easing-smooth);
        position: relative;
    }}

    .notification-item:hover {{
        background: var(--background-alt);
    }}

    .notification-item.unread {{
        background: rgba(99, 102, 241, 0.02);
        border-left: 4px solid var(--primary);
    }}

    /* ===== ACHIEVEMENT COMPONENTS ===== */
    .achievement-badge {{
        display: inline-flex;
        align-items: center;
        padding: var(--spacing-sm) var(--spacing-md);
        background: var(--gradient-primary);
        color: var(--text-light);
        border-radius: var(--radius-full);
        font-size: 0.85rem;
        font-weight: 600;
        margin: var(--spacing-xs);
        box-shadow: var(--shadow);
        transition: transform var(--duration-normal) var(--easing-bounce);
    }}

    .achievement-badge:hover {{
        transform: translateY(-2px) scale(1.05);
    }}

    /* ===== RECOMMENDATION COMPONENTS ===== */
    .recommendation-carousel {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: var(--spacing-lg);
    }}

    .recommendation-card {{
        background: var(--surface);
        border-radius: var(--radius-lg);
        border: 1px solid var(--border);
        overflow: hidden;
        transition: all var(--duration-normal) var(--easing-smooth);
        position: relative;
    }}

    .recommendation-card::after {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(45deg, rgba(99, 102, 241, 0.1) 0%, rgba(139, 92, 246, 0.1) 100%);
        opacity: 0;
        transition: opacity var(--duration-normal) var(--easing-smooth);
        pointer-events: none;
    }}

    .recommendation-card:hover {{
        transform: translateY(-6px);
        box-shadow: var(--shadow-lg);
        border-color: var(--primary-light);
    }}

    .recommendation-card:hover::after {{
        opacity: 1;
    }}

    /* ===== PROFILE COMPONENTS ===== */
    .skill-radar {{
        background: var(--gradient-surface);
        border-radius: var(--radius-lg);
        padding: var(--spacing-xl);
        box-shadow: var(--shadow);
    }}

    .profile-stat {{
        text-align: center;
        padding: var(--spacing-lg);
        background: var(--surface);
        border-radius: var(--radius-md);
        border: 1px solid var(--border);
        transition: all var(--duration-normal) var(--easing-smooth);
    }}

    .profile-stat:hover {{
        transform: translateY(-4px);
        box-shadow: var(--shadow-md);
        border-color: var(--primary-light);
    }}

    /* ===== ANIMATIONS ===== */
    .fade-in {{
        animation: fadeIn var(--duration-slow) var(--easing-smooth);
    }}

    @keyframes fadeIn {{
        from {{ 
            opacity: 0; 
            transform: translateY(30px) scale(0.95); 
        }}
        to {{ 
            opacity: 1; 
            transform: translateY(0) scale(1); 
        }}
    }}

    .slide-in {{
        animation: slideIn var(--duration-normal) var(--easing-smooth);
    }}

    @keyframes slideIn {{
        from {{ 
            transform: translateX(-30px); 
            opacity: 0; 
        }}
        to {{ 
            transform: translateX(0); 
            opacity: 1; 
        }}
    }}

    .bounce-in {{
        animation: bounceIn var(--duration-slow) var(--easing-bounce);
    }}

    @keyframes bounceIn {{
        0% {{ 
            opacity: 0;
            transform: scale(0.3) rotateZ(-10deg);
        }}
        50% {{ 
            opacity: 1;
            transform: scale(1.05) rotateZ(5deg);
        }}
        70% {{ 
            transform: scale(0.9) rotateZ(-2deg);
        }}
        100% {{ 
            opacity: 1;
            transform: scale(1) rotateZ(0deg);
        }}
    }}

    .pulse {{
        animation: pulse 2s infinite;
    }}

    @keyframes pulse {{
        0%, 100% {{ transform: scale(1); }}
        50% {{ transform: scale(1.05); }}
    }}

    /* ===== SPECIAL EFFECTS ===== */
    .glassmorphism {{
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }}

    .glow-effect {{
        box-shadow: var(--shadow-glow);
        animation: glow 3s ease-in-out infinite alternate;
    }}

    @keyframes glow {{
        from {{ box-shadow: var(--shadow-glow); }}
        to {{ box-shadow: 0 0 60px rgba(99, 102, 241, 0.4); }}
    }}

    /* ===== MODAL ENHANCEMENTS ===== */
    .feedback-modal .modal-content {{
        border-radius: var(--radius-lg);
        border: none;
        box-shadow: var(--shadow-xl);
        overflow: hidden;
    }}

    .feedback-modal .modal-header {{
        background: var(--gradient-primary);
        color: var(--text-light);
        border: none;
        padding: var(--spacing-xl);
    }}

    .feedback-modal .modal-body {{
        padding: var(--spacing-xl);
    }}

    /* ===== QUIZ TIMER ===== */
    .quiz-timer {{
        background: var(--surface);
        border-radius: var(--radius-full);
        padding: var(--spacing-sm) var(--spacing-lg);
        border: 2px solid var(--border);
        font-weight: 600;
        transition: all var(--duration-normal) var(--easing-smooth);
    }}

    .quiz-timer.warning {{
        border-color: var(--warning);
        color: var(--warning);
        animation: timerPulse 1s infinite;
    }}

    @keyframes timerPulse {{
        0%, 100% {{ transform: scale(1); }}
        50% {{ transform: scale(1.05); }}
    }}

    .quiz-timer.danger {{
        border-color: var(--error);
        color: var(--error);
        animation: timerUrgent 0.5s infinite alternate;
    }}

    @keyframes timerUrgent {{
        0% {{ 
            transform: scale(1);
            box-shadow: 0 0 10px rgba(239, 68, 68, 0.3);
        }}
        100% {{ 
            transform: scale(1.1);
            box-shadow: 0 0 20px rgba(239, 68, 68, 0.6);
        }}
    }}

    /* ===== CONFETTI ANIMATION ===== */
    .confetti {{
        position: fixed;
        width: 10px;
        height: 10px;
        background: var(--primary);
        animation: confetti-fall 3s linear infinite;
    }}

    .confetti:nth-child(odd) {{ background: var(--secondary); }}
    .confetti:nth-child(even) {{ background: var(--accent); }}
    .confetti:nth-child(3n) {{ background: var(--success); }}
    .confetti:nth-child(4n) {{ background: var(--warning); }}

    @keyframes confetti-fall {{
        to {{
            transform: translateY(100vh) rotate(360deg);
        }}
    }}

    /* ===== LOADING STATES ===== */
    .skeleton {{
        background: linear-gradient(90deg, #f0f0f0 25%, #e0e0e0 50%, #f0f0f0 75%);
        background-size: 200% 100%;
        animation: skeleton-loading 1.5s infinite;
    }}

    @keyframes skeleton-loading {{
        0% {{ background-position: 200% 0; }}
        100% {{ background-position: -200% 0; }}
    }}

    .spinner {{
        border: 3px solid var(--border);
        border-top: 3px solid var(--primary);
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
    }}

    @keyframes spin {{
        0% {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
    }}

    /* ===== TOOLTIP ENHANCEMENTS ===== */
    .tooltip {{
        position: relative;
        cursor: help;
    }}

    .tooltip::before {{
        content: attr(data-tooltip);
        position: absolute;
        bottom: 125%;
        left: 50%;
        transform: translateX(-50%);
        background: var(--surface-dark);
        color: var(--text-light);
        padding: var(--spacing-sm) var(--spacing-md);
        border-radius: var(--radius);
        font-size: 0.8rem;
        white-space: nowrap;
        opacity: 0;
        pointer-events: none;
        transition: opacity var(--duration-normal) var(--easing-smooth);
        z-index: 1000;
    }}

    .tooltip::after {{
        content: '';
        position: absolute;
        bottom: 118%;
        left: 50%;
        transform: translateX(-50%);
        border: 5px solid transparent;
        border-top-color: var(--surface-dark);
        opacity: 0;
        pointer-events: none;
        transition: opacity var(--duration-normal) var(--easing-smooth);
    }}

    .tooltip:hover::before,
    .tooltip:hover::after {{
        opacity: 1;
    }}

    /* ===== SCROLL ENHANCEMENTS ===== */
    .custom-scrollbar {{
        scrollbar-width: thin;
        scrollbar-color: var(--primary-light) var(--background-alt);
    }}

    .custom-scrollbar::-webkit-scrollbar {{
        width: 8px;
        height: 8px;
    }}

    .custom-scrollbar::-webkit-scrollbar-track {{
        background: var(--background-alt);
        border-radius: var(--radius-full);
    }}

    .custom-scrollbar::-webkit-scrollbar-thumb {{
        background: var(--primary-light);
        border-radius: var(--radius-full);
        transition: background var(--duration-normal) var(--easing-smooth);
    }}

    .custom-scrollbar::-webkit-scrollbar-thumb:hover {{
        background: var(--primary);
    }}

    /* ===== RESPONSIVE DESIGN ===== */
    @media (max-width: 1200px) {{
        .course-grid {{
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        }}
        
        .recommendation-carousel {{
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        }}
    }}

    @media (max-width: 1024px) {{
        .sidebar-col {{
            width: 240px;
        }}

        .main-content {{
            padding: var(--spacing-xl);
        }}

        .course-grid {{
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: var(--spacing-lg);
        }}

        .dashboard-card {{
            padding: var(--spacing-lg);
        }}
    }}

    @media (max-width: 768px) {{
        :root {{
            --spacing-xs: 0.125rem;
            --spacing-sm: 0.25rem;
            --spacing-md: 0.75rem;
            --spacing-lg: 1rem;
            --spacing-xl: 1.5rem;
            --spacing-2xl: 2rem;
        }}

        .sidebar-col {{
            position: fixed;
            width: 100%;
            height: 100vh;
            transform: translateX(-100%);
            transition: transform var(--duration-normal) var(--easing-smooth);
            z-index: 9999;
        }}

        .sidebar-col.mobile-open {{
            transform: translateX(0);
        }}

        .main-content {{
            padding: var(--spacing-lg);
        }}

        .course-grid {{
            grid-template-columns: 1fr;
            gap: var(--spacing-md);
        }}

        .recommendation-carousel {{
            grid-template-columns: 1fr;
            gap: var(--spacing-md);
        }}

        .card-header {{
            font-size: 1.25rem;
        }}

        .btn {{
            padding: var(--spacing-sm) var(--spacing-lg);
            font-size: 0.9rem;
        }}

        .form-input {{
            padding: var(--spacing-sm) var(--spacing-md);
        }}

        .dashboard-card {{
            padding: var(--spacing-lg);
            margin-bottom: var(--spacing-lg);
        }}
    }}

    @media (max-width: 480px) {{
        .main-content {{
            padding: var(--spacing-md);
        }}

        .card-header {{
            font-size: 1.125rem;
        }}

        .course-card,
        .dashboard-card {{
            padding: var(--spacing-md);
        }}

        .btn {{
            padding: var(--spacing-xs) var(--spacing-md);
            font-size: 0.85rem;
            min-height: 40px;
        }}

        .nav-link {{
            padding: var(--spacing-sm) var(--spacing-md);
        }}

        .sidebar-header {{
            padding: var(--spacing-lg);
        }}
    }}

    /* ===== DARK MODE SUPPORT ===== */
    @media (prefers-color-scheme: dark) {{
        :root {{
            --background: #0f172a;
            --background-alt: #1e293b;
            --surface: #1e293b;
            --surface-elevated: #334155;
            --surface-card: #1e293b;
            --text-primary: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-tertiary: #94a3b8;
            --text-muted: #64748b;
            --border: #334155;
            --border-light: #475569;
        }}

        .dashboard-card {{
            background: var(--surface);
            border-color: var(--border);
        }}

        .sidebar {{
            background: var(--gradient-dark);
        }}

        .form-input {{
            background: var(--surface);
            border-color: var(--border);
            color: var(--text-primary);
        }}

        .form-input:focus {{
            border-color: var(--primary);
            box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.2);
        }}

        .course-card {{
            background: var(--surface);
        }}

        .answer-option label {{
            background: var(--surface);
            border-color: var(--border);
            color: var(--text-primary);
        }}

        .answer-option label:hover {{
            background: var(--surface-elevated);
        }}
    }}

    /* ===== ACCESSIBILITY ENHANCEMENTS ===== */
    @media (prefers-reduced-motion: reduce) {{
        * {{
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }}

        .fade-in,
        .slide-in,
        .bounce-in {{
            animation: none;
        }}
    }}

    .focus-visible {{
        outline: 3px solid var(--primary);
        outline-offset: 2px;
    }}

    .sr-only {{
        position: absolute;
        width: 1px;
        height: 1px;
        padding: 0;
        margin: -1px;
        overflow: hidden;
        clip: rect(0, 0, 0, 0);
        white-space: nowrap;
        border: 0;
    }}

    /* ===== HIGH CONTRAST MODE ===== */
    @media (prefers-contrast: high) {{
        :root {{
            --border: #000000;
            --text-primary: #000000;
            --text-secondary: #000000;
            --primary: #0000ff;
            --success: #008000;
            --error: #ff0000;
            --warning: #ffaa00;
        }}

        .btn {{
            border: 2px solid currentColor;
        }}

        .dashboard-card {{
            border: 2px solid var(--border);
        }}
    }}

    /* ===== PRINT STYLES ===== */
    @media print {{
        .sidebar,
        .btn,
        .nav-link {{
            display: none !important;
        }}

        .main-content {{
            padding: 0;
            max-width: 100%;
        }}

        .dashboard-card {{
            border: 1px solid #000;
            box-shadow: none;
            break-inside: avoid;
            margin-bottom: 1rem;
        }}

        body {{
            background: white;
            color: black;
        }}
    }}
    """