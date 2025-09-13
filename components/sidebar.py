"""
Sidebar Navigation Component - UPDATED VERSION
Enhanced sidebar with proper AI Recommendations navigation and visual indicators
"""

import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
import uuid

def create_sidebar(current_path='/', user_data=None, notifications=None):
    """Create responsive sidebar with navbar-style navigation, notifications, logout, and collapse functionality"""
    if notifications is None:
        notifications = []
    
    # Enhanced navigation items with AI indicator
    nav_items = [
        {'path': '/dashboard', 'icon': 'fas fa-tachometer-alt', 'label': 'Dashboard'},
        {'path': '/courses', 'icon': 'fas fa-book', 'label': 'Courses'},
        {'path': '/profile', 'icon': 'fas fa-user', 'label': 'Profile'},
        {'path': '/recommendations', 'icon': 'fas fa-robot', 'label': 'AI Recommendations', 'ai_powered': True}
    ]
    
    sidebar_items = []
    
    # Toggle button for collapsing/expanding
    sidebar_items.append(
        html.Div([
            html.Button([
                html.I(id='sidebar-toggle-icon', className="fas fa-chevron-left", style={'fontSize': '1.2rem'})
            ], id='sidebar-toggle-btn', style={
                'background': 'transparent',
                'border': 'none',
                'color': '#5b21b6',
                'padding': '1rem',
                'width': '100%',
                'textAlign': 'left',
                'cursor': 'pointer'
            })
        ], style={'borderBottom': '1px solid rgba(91, 33, 182, 0.2)'})
    )
    
    # Enhanced Logo/Brand section with AI indicator
    sidebar_items.append(
        html.Div([
            html.Div([
                html.I(className="fas fa-brain me-2", style={
                    'fontSize': '2rem', 
                    'marginBottom': '0.5rem', 
                    'color': '#5b21b6',
                    'animation': 'pulse 2s infinite'
                }),
                html.H4("Learning Platform", className="mb-0 sidebar-brand", style={
                    'fontWeight': '700', 
                    'fontSize': '1.5rem', 
                    'color': '#5b21b6'
                }),
                html.Small([
                    html.I(className="fas fa-magic me-1", style={'color': '#8b5cf6', 'fontSize': '0.8rem'}),
                    "AI-Powered"
                ], className="sidebar-brand", style={
                    'opacity': '0.8', 
                    'color': '#8b5cf6',
                    'fontWeight': '500'
                })
            ], style={
                'textAlign': 'center',
                'padding': '2rem 1rem',
                'borderBottom': '1px solid rgba(91, 33, 182, 0.2)',
                'marginBottom': '1rem'
            })
        ], className="sidebar-content")
    )
    
    # Enhanced Navigation items with AI indicators
    for item in nav_items:
        is_active = current_path == item['path'] or (current_path and current_path.startswith(item['path']) and item['path'] != '/')
        is_ai_powered = item.get('ai_powered', False)
        
        # Enhanced styling for AI-powered items
        nav_style = {
            'display': 'flex',
            'alignItems': 'center',
            'padding': '0.75rem 1.5rem',
            'borderRadius': '10px',
            'margin': '0.25rem 1rem',
            'background': 'rgba(91, 33, 182, 0.2)' if is_active else 'transparent',
            'border': '1px solid rgba(91, 33, 182, 0.3)' if is_active else 'none',
            'transition': 'all 0.3s ease-in-out',
            'color': '#5b21b6',
            'width': '100%',
            'textAlign': 'left',
            'position': 'relative'
        }
        
        if is_ai_powered and not is_active:
            nav_style['background'] = 'linear-gradient(135deg, rgba(139, 92, 246, 0.1), rgba(139, 92, 246, 0.05))'
            nav_style['border'] = '1px solid rgba(139, 92, 246, 0.2)'
        
        nav_content = [
            html.I(className=f"{item['icon']} me-2", style={
                'fontSize': '1.2rem', 
                'color': '#8b5cf6' if is_ai_powered else '#5b21b6'
            })
        ]
        
        if is_ai_powered:
            # Add pulsing AI indicator
            nav_content.append(
                html.Div([
                    html.I(className="fas fa-sparkles", style={
                        'fontSize': '0.7rem',
                        'color': '#8b5cf6',
                        'animation': 'pulse 1.5s infinite',
                        'position': 'absolute',
                        'top': '0.25rem',
                        'right': '0.25rem'
                    })
                ], style={'position': 'relative'})
            )
        
        nav_content.append(
            html.Span(item['label'], className="sidebar-nav-label", style={
                'fontWeight': '600', 
                'fontSize': '0.95rem', 
                'color': '#8b5cf6' if is_ai_powered else '#5b21b6'
            })
        )
        
        nav_item = dcc.Link([
            html.Div(nav_content, className="nav-item-content", style=nav_style)
        ], href=item['path'], className="nav-item-hover", style={'textDecoration': 'none'})
        
        sidebar_items.append(html.Div(nav_item, className="sidebar-content"))
    
    # AI Status indicator section
    sidebar_items.append(
        html.Div([
            html.Hr(className="sidebar-content", style={
                'borderColor': 'rgba(139, 92, 246, 0.3)', 
                'margin': '1rem'
            }),
            html.Div([
                html.Div([
                    html.I(className="fas fa-brain me-2", style={
                        'color': '#10b981',
                        'fontSize': '1rem'
                    }),
                    html.Span("AI Assistant Online", style={
                        'color': '#5b21b6',
                        'fontSize': '0.85rem',
                        'fontWeight': '600'
                    }),
                    html.Div([
                        html.Span("●", style={
                            'color': '#10b981',
                            'fontSize': '0.8rem',
                            'marginLeft': '0.5rem',
                            'animation': 'pulse 2s infinite'
                        })
                    ])
                ], style={
                    'display': 'flex',
                    'alignItems': 'center',
                    'justifyContent': 'space-between',
                    'padding': '0.5rem 1rem',
                    'background': 'rgba(16, 185, 129, 0.1)',
                    'borderRadius': '8px',
                    'margin': '0 1rem',
                    'border': '1px solid rgba(16, 185, 129, 0.2)'
                })
            ], className="sidebar-content")
        ])
    )
    
    # Notifications section (existing code remains the same)
    unread_count = sum(1 for n in notifications if not n.get('read', True))
    if notifications:
        sidebar_items.append(
            html.Hr(className="sidebar-content", style={'borderColor': 'rgba(91, 33, 182, 0.2)', 'margin': '1rem'})
        )
        
        # Header with unread badge
        header = html.H6([
            "Notifications",
            html.Span(str(unread_count), className="badge bg-danger ms-2", style={
                'fontSize': '0.75rem',
                'padding': '0.35em 0.65em',
                'borderRadius': '12px',
                'transform': 'scale(1)',
                'transition': 'transform 0.2s ease-in-out'
            }) if unread_count > 0 else ""
        ], className="sidebar-content", style={'padding': '0 1.5rem', 'marginBottom': '0.5rem', 'color': '#5b21b6'})
        
        sidebar_items.append(header)
        
        for notif in notifications[:5]:
            icon_color = {
                'success': '#10b981',
                'info': '#3b82f6',
                'warning': '#f59e0b',
                'error': '#ef4444'
            }.get(notif.get('type', 'info'), '#5b21b6')
            
            item = html.Div([
                html.I(className=notif.get('icon', 'fas fa-bell'), style={
                    'fontSize': '1rem',
                    'color': icon_color,
                    'marginRight': '0.75rem'
                }),
                html.Div([
                    html.Span(notif.get('title', 'Notification'), className="sidebar-notif-title", style={
                        'color': '#5b21b6',
                        'fontSize': '0.9rem',
                        'fontWeight': '600'
                    }),
                    html.Small(
                        notif.get('message', '')[:50] + '...' if len(notif.get('message', '')) > 50 else notif.get('message', ''),
                        className="sidebar-notif-message",
                        style={
                            'color': 'rgba(91, 33, 182, 0.8)',
                            'display': 'block',
                            'fontSize': '0.8rem',
                            'lineHeight': '1.3'
                        }
                    )
                ], style={'flex': '1'}),
                html.Span('●', style={
                    'color': '#ff4444',
                    'fontSize': '1.5rem',
                    'marginLeft': '0.5rem',
                    'animation': 'pulse 1.5s infinite'
                }) if not notif.get('read', True) else ""
            ], className="notification-item sidebar-content", style={
                'display': 'flex',
                'alignItems': 'center',
                'padding': '0.75rem 1rem',
                'borderRadius': '10px',
                'margin': '0.5rem 1rem',
                'background': 'rgba(255, 255, 255, 0.9)' if not notif.get('read', True) else 'rgba(255, 255, 255, 0.5)',
                'boxShadow': '0 2px 6px rgba(0, 0, 0, 0.1)',
                'transition': 'all 0.3s ease-in-out'
            })
            
            sidebar_items.append(item)
    
    # User info and logout section (existing code remains the same)
    user_name = user_data.get('name', 'User') if user_data else 'User'
    user_avatar = user_data.get('avatar', '👨‍🎓') if user_data else '👨‍🎓'
    
    sidebar_items.append(
        html.Div([
            html.Hr(className="sidebar-content", style={'borderColor': 'rgba(91, 33, 182, 0.2)', 'margin': '2rem 1rem 1rem 1rem'}),
            
            # User info
            html.Div([
                html.Div([
                    html.Span(user_avatar, style={'fontSize': '1.5rem', 'marginRight': '0.5rem'}),
                    html.Span(user_name, className="sidebar-user-name", style={'fontWeight': '600', 'fontSize': '0.9rem', 'color': '#5b21b6'})
                ], style={
                    'display': 'flex',
                    'alignItems': 'center',
                    'padding': '1rem 1.5rem 0.5rem 1.5rem'
                })
            ], className="sidebar-content"),
            
            # Logout button
            html.Div([
                dcc.Link([
                    html.Button([
                        html.I(className="fas fa-sign-out-alt me-2", style={'fontSize': '1rem', 'color': '#5b21b6'}),
                        html.Span("Logout", className="sidebar-logout-label", style={'fontWeight': '500', 'fontSize': '0.85rem', 'color': '#5b21b6'})
                    ], 
                    id='logout-btn',
                    className="logout-button",
                    style={
                        'background': 'rgba(239, 68, 68, 0.2)',
                        'border': '1px solid rgba(239, 68, 68, 0.4)',
                        'color': '#5b21b6',
                        'borderRadius': '8px',
                        'padding': '0.5rem 1rem',
                        'fontSize': '0.85rem',
                        'fontWeight': '500',
                        'cursor': 'pointer',
                        'transition': 'all 0.3s ease-in-out',
                        'width': '100%',
                        'display': 'flex',
                        'alignItems': 'center',
                        'justifyContent': 'center'
                    })
                ], href='/logout')
            ], className="sidebar-content", style={'padding': '0.5rem 1.5rem 1rem 1.5rem'})
        ], className="sidebar-content")
    )
    
    return html.Div([
        dcc.Store(id='sidebar-state', data={'is_collapsed': False}),
        html.Div(
            sidebar_items,
            id='sidebar-container',
            className='sidebar slide-in',
            style={
                'background': 'linear-gradient(135deg, #f3e8ff 0%, #ddd6fe 100%)',
                'color': '#5b21b6',
                'width': '280px',
                'height': '100vh',
                'position': 'fixed',
                'left': '0',
                'top': '0',
                'overflowY': 'auto',
                'boxShadow': '4px 0 12px rgba(0,0,0,0.15)',
                'zIndex': '1000',
                'transition': 'width 0.3s ease-in-out'
            }
        )
    ])

# Enhanced CSS with AI-specific animations
sidebar_css = """
<style>
@keyframes slideIn {
    from { transform: translateX(-100%); }
    to { transform: translateX(0); }
}

@keyframes pulse {
    0% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.1); opacity: 0.7; }
    100% { transform: scale(1); opacity: 1; }
}

@keyframes glow {
    0% { box-shadow: 0 0 5px rgba(139, 92, 246, 0.3); }
    50% { box-shadow: 0 0 20px rgba(139, 92, 246, 0.6); }
    100% { box-shadow: 0 0 5px rgba(139, 92, 246, 0.3); }
}

.sidebar {
    transition: all 0.3s ease-in-out;
}

.sidebar-collapsed {
    width: 60px !important;
}

.sidebar-collapsed .sidebar-content {
    display: none;
}

.sidebar-collapsed .sidebar-brand,
.sidebar-collapsed .sidebar-nav-label,
.sidebar-collapsed .sidebar-notif-title,
.sidebar-collapsed .sidebar-notif-message,
.sidebar-collapsed .sidebar-user-name,
.sidebar-collapsed .sidebar-logout-label {
    display: none;
}

.nav-item-hover:hover > .nav-item-content {
    background: rgba(139, 92, 246, 0.2) !important;
    transform: translateX(6px);
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    animation: glow 0.3s ease-in-out;
}

.nav-item-content {
    transition: all 0.3s ease-in-out;
}

.notification-item:hover {
    background: rgba(255, 255, 255, 1) !important;
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
}

.logout-button:hover {
    background: rgba(239, 68, 68, 0.4) !important;
    border-color: rgba(239, 68, 68, 0.6) !important;
    transform: translateY(-2px);
    box-shadow: 0 2px 8px rgba(239, 68, 68, 0.3);
}

.logout-button:active {
    transform: translateY(0);
}

.sidebar::-webkit-scrollbar {
    width: 8px;
}

.sidebar::-webkit-scrollbar-track {
    background: rgba(91, 33, 182, 0.1);
    border-radius: 4px;
}

.sidebar::-webkit-scrollbar-thumb {
    background: rgba(91, 33, 182, 0.3);
    border-radius: 4px;
}

.sidebar::-webkit-scrollbar-thumb:hover {
    background: rgba(91, 33, 182, 0.5);
}
</style>
"""

@callback(
    [Output('sidebar-container', 'style'),
     Output('sidebar-toggle-icon', 'className'),
     Output('sidebar-state', 'data')],
    Input('sidebar-toggle-btn', 'n_clicks'),
    State('sidebar-state', 'data'),
    prevent_initial_call=True
)
def toggle_sidebar(n_clicks, sidebar_state):
    """Toggle sidebar collapse/expand state"""
    if not n_clicks:
        return dash.no_update, dash.no_update, dash.no_update
    
    is_collapsed = not sidebar_state.get('is_collapsed', False)
    
    new_style = {
        'background': 'linear-gradient(135deg, #f3e8ff 0%, #ddd6fe 100%)',
        'color': '#5b21b6',
        'width': '60px' if is_collapsed else '280px',
        'height': '100vh',
        'position': 'fixed',
        'left': '0',
        'top': '0',
        'overflowY': 'auto',
        'boxShadow': '4px 0 12px rgba(0,0,0,0.15)',
        'zIndex': '1000',
        'transition': 'width 0.3s ease-in-out'
    }
    
    icon_class = "fas fa-chevron-right" if is_collapsed else "fas fa-chevron-left"
    
    return new_style, icon_class, {'is_collapsed': is_collapsed}