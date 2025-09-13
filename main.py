# app.py - Main application file integrating auth.py with fixed layout
import dash
from dash import dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc
from datetime import datetime
import uuid

# Import components and auth utilities
from components.dashboard import create_dashboard_page
from components.quiz import create_quiz_page
from components.courses import create_courses_page
from components.chapter import create_chapter_page
from utils.auth import create_login_form, create_register_form, register_auth_callbacks
from database.database import DatabaseManager

# Navigation component
def create_navbar(user_data):
    """Create navigation bar for authenticated users"""
    return dbc.Navbar([
        dbc.Container([
            dbc.NavbarBrand([
                html.I(className="fas fa-brain me-2"),
                "Learning Platform"
            ], href="/dashboard", style={'fontWeight': '700', 'fontSize': '1.5rem'}),
            
            dbc.Nav([
                dbc.NavItem(dbc.NavLink([
                    html.I(className="fas fa-tachometer-alt me-2"),
                    "Dashboard"
                ], href="/dashboard", active="exact")),
                dbc.NavItem(dbc.NavLink([
                    html.I(className="fas fa-book me-2"),
                    "Courses"
                ], href="/courses", active="exact")),
                dbc.NavItem(dbc.NavLink([
                    html.I(className="fas fa-user me-2"),
                    "Profile"
                ], href="/profile", active="exact")),
            ], navbar=True, className="me-auto"),
            
            dbc.Nav([
                dbc.NavItem([
                    html.Div([
                        html.Span(user_data.get('avatar', '👨‍🎓'), style={'fontSize': '1.5rem', 'marginRight': '0.5rem'}),
                        html.Span(user_data.get('name', 'User'), style={'color': 'white', 'fontWeight': '600'})
                    ], style={'display': 'flex', 'alignItems': 'center'})
                ]),
                dbc.NavItem([
                    dbc.Button([
                        html.I(className="fas fa-sign-out-alt me-2"),
                        "Logout"
                    ], id="logout-btn", color="outline-light", size="sm", className="ms-3")
                ])
            ], navbar=True)
        ], fluid=True)
    ], color="primary", dark=True, className="navbar-custom mb-4")

# Initialize the Dash app
app = dash.Dash(__name__, 
                external_stylesheets=[dbc.themes.BOOTSTRAP, 
                                    'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css'],
                suppress_callback_exceptions=True)

# Main app layout including dcc.Store components
app.layout = html.Div([
    dcc.Store(id='user-session', storage_type='session'),
    dcc.Store(id='notification-store', storage_type='session'),
    dcc.Location(id='url', refresh=False),
    html.Div(id='auth-content', className="auth-container", style={
        'position': 'relative', 
        'zIndex': '2',
        'minHeight': '100vh',
        'display': 'flex',
        'alignItems': 'center',
        'justifyContent': 'center',
        'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%)',
        'padding': '2rem'
    }),
    html.Div([
        html.Div(className="floating-shape shape-1"),
        html.Div(className="floating-shape shape-2"),
        html.Div(className="floating-shape shape-3"),
        html.Div(className="floating-shape shape-4"),
    ], style={
        'position': 'fixed',
        'top': '0',
        'left': '0',
        'width': '100%',
        'height': '100%',
        'zIndex': '1',
        'overflow': 'hidden'
    }),
    html.Div(id='notification-toast')
])

# CSS styles (same as before, kept for brevity)
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            :root {
                --primary-purple: #6366f1;
                --primary: #6366f1;
            }
            body {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                background: #f8fafc;
                margin: 0;
                padding: 0;
            }
            .auth-container {
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .auth-card {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(20px);
                border-radius: 20px;
                padding: 3rem 2.5rem;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
                border: 1px solid rgba(255, 255, 255, 0.2);
                max-width: 420px;
                width: 100%;
                animation: slideUp 0.6s ease-out;
            }
            @keyframes slideUp {
                from { opacity: 0; transform: translateY(30px); }
                to { opacity: 1; transform: translateY(0); }
            }
            @keyframes pulse {
                0%, 100% { transform: scale(1); }
                50% { transform: scale(1.05); }
            }
            @keyframes bounce {
                0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
                40% { transform: translateY(-10px); }
                60% { transform: translateY(-5px); }
            }
            .floating-shape {
                position: absolute;
                border-radius: 50%;
                background: linear-gradient(45deg, rgba(102, 126, 234, 0.1), rgba(147, 197, 253, 0.1));
                animation: float 6s ease-in-out infinite;
            }
            .shape-1 { width: 100px; height: 100px; top: 20%; left: 10%; animation-delay: -0.5s; }
            .shape-2 { width: 150px; height: 150px; top: 60%; right: 10%; animation-delay: -2s; }
            .shape-3 { width: 80px; height: 80px; bottom: 20%; left: 20%; animation-delay: -3.5s; }
            .shape-4 { width: 120px; height: 120px; top: 30%; right: 30%; animation-delay: -1s; }
            @keyframes float {
                0%, 100% { transform: translateY(0px) rotate(0deg); }
                33% { transform: translateY(-20px) rotate(120deg); }
                66% { transform: translateY(20px) rotate(240deg); }
            }
            .modern-input {
                border-radius: 12px !important;
                border: 2px solid #e5e7eb !important;
                padding: 0.875rem 1rem !important;
                font-size: 1rem !important;
                transition: all 0.3s ease !important;
                background: #f9fafb !important;
            }
            .modern-input:focus {
                border-color: var(--primary-purple) !important;
                box-shadow: 0 0 0 0.2rem rgba(99, 102, 241, 0.25) !important;
                background: white !important;
            }
            .modern-btn-primary {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
                border: none !important;
                border-radius: 12px !important;
                padding: 0.875rem !important;
                font-size: 1rem !important;
                font-weight: 600 !important;
                color: white !important;
                transition: all 0.3s ease !important;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
            }
            .modern-btn-primary:hover {
                transform: translateY(-2px) !important;
                box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6) !important;
            }
            .dashboard-card {
                background: white;
                border: 1px solid #e5e7eb;
                border-radius: 16px;
                padding: 1.5rem;
                box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
                transition: all 0.3s ease;
            }
            .dashboard-card:hover {
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
                transform: translateY(-2px);
            }
            .fade-in {
                animation: fadeIn 0.6s ease-in;
            }
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            .navbar-custom {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border-bottom: none;
                box-shadow: 0 2px 20px rgba(0, 0, 0, 0.1);
            }
            .navbar-brand {
                font-weight: 700;
                font-size: 1.5rem;
            }
            .alert-custom {
                border: none;
                border-radius: 12px;
                padding: 1rem 1.5rem;
                margin-bottom: 1rem;
                animation: slideDown 0.3s ease-out;
            }
            @keyframes slideDown {
                from { opacity: 0; transform: translateY(-10px); }
                to { opacity: 1; transform: translateY(0); }
            }
            .loading-spinner {
                border: 3px solid #f3f3f3;
                border-top: 3px solid var(--primary-purple);
                border-radius: 50%;
                width: 20px;
                height: 20px;
                animation: spin 1s linear infinite;
                display: inline-block;
                margin-right: 0.5rem;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            @media (max-width: 768px) {
                .auth-card { margin: 1rem; padding: 2rem 1.5rem; }
                .dashboard-card { padding: 1rem; }
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

@app.callback(
    Output('auth-content', 'children'),
    Input('url', 'pathname'),
    State('user-session', 'data'),
    prevent_initial_call=False
)
def display_page(pathname, user_session):
    """Render page content based on URL pathname"""
    # Handle authentication routes
    if pathname in ['/auth/login', '/auth/register', '/']:
        return create_login_form() if pathname in ['/auth/login', '/'] else create_register_form()
    
    # Redirect unauthenticated users to login
    if not user_session or not user_session.get('is_authenticated', False):
        return create_login_form()
    
    # Handle chapter page
    if pathname.startswith('/chapter/'):
        chapter_id = pathname.split('/')[-1]
        parts = chapter_id.rsplit('_', 1)
        if len(parts) != 2:
            return create_404_page()
        course_id, chapter_num = parts
        return create_chapter_page(course_id, chapter_num, user_session)
    
    # Handle quiz page
    if pathname.startswith('/quiz/'):
        chapter_id = pathname.split('/')[-1]
        parts = chapter_id.rsplit('_', 1)
        if len(parts) != 2:
            return create_404_page()
        course_id, chapter_num = parts
        return create_quiz_page(f"{course_id}_{chapter_num}", user_session)
    
    # Handle other routes
    if pathname == '/dashboard':
        return create_dashboard_page(user_session)
    elif pathname == '/courses':
        return create_courses_page(user_session)
    elif pathname == '/profile':
        return create_profile_page(user_session)
    
    # Default to 404 page
    return create_404_page()


# Profile page
def create_profile_page(user_data):
    """Create user profile page"""
    if not user_data:
        return html.Div("Please log in to view your profile", className="container-fluid")
    
    try:
        db = DatabaseManager()
        user_id = user_data['user_id']
        
        # Get user statistics
        progress = db.get_user_progress(user_id)
        quiz_history = db.get_quiz_history(user_id)
        notifications = db.get_notifications(user_id)
        
        total_courses = len(progress)
        completed_courses = sum(1 for course_progress in progress.values() 
                              if all(ch.get('is_completed', False) for ch in course_progress.values()))
        total_quizzes = len(quiz_history)
        passed_quizzes = len([q for q in quiz_history if q.get('percentage', 0) >= 70])
        avg_score = sum(q.get('percentage', 0) for q in quiz_history) / total_quizzes if total_quizzes > 0 else 0
        
        return html.Div([
            create_navbar(user_data),
            html.Div([
                # Profile Header
                html.Div([
                    html.Div([
                        html.Span(user_data.get('avatar', '👨‍🎓'), style={
                            'fontSize': '4rem', 
                            'marginRight': '2rem'
                        }),
                        html.Div([
                            html.H2(user_data.get('name', 'User'), style={
                                'color': 'var(--primary-purple)', 
                                'marginBottom': '0.5rem'
                            }),
                            html.P(user_data.get('email', ''), style={
                                'color': '#6b7280', 
                                'marginBottom': '0.5rem'
                            }),
                            html.Div([
                                html.Span(f"Member since {user_data.get('created_at', '').split('T')[0]}", 
                                        style={'color': '#9ca3af', 'fontSize': '0.9rem'})
                            ])
                        ])
                    ], style={'display': 'flex', 'alignItems': 'center'})
                ], className="dashboard-card mb-4"),
                
                # Statistics Cards
                html.Div([
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-book", style={'fontSize': '2rem', 'color': '#6366f1', 'marginBottom': '1rem'}),
                            html.H3(str(total_courses), style={'color': '#6366f1', 'fontWeight': '700'}),
                            html.P("Courses Enrolled", style={'color': '#6b7280'})
                        ], className="dashboard-card text-center")
                    ], className="col-md-3"),
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-trophy", style={'fontSize': '2rem', 'color': '#10b981', 'marginBottom': '1rem'}),
                            html.H3(str(completed_courses), style={'color': '#10b981', 'fontWeight': '700'}),
                            html.P("Courses Completed", style={'color': '#6b7280'})
                        ], className="dashboard-card text-center")
                    ], className="col-md-3"),
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-chart-line", style={'fontSize': '2rem', 'color': '#f59e0b', 'marginBottom': '1rem'}),
                            html.H3(f"{(passed_quizzes/total_quizzes*100):.0f}%" if total_quizzes > 0 else "0%", 
                                   style={'color': '#f59e0b', 'fontWeight': '700'}),
                            html.P("Quiz Success Rate", style={'color': '#6b7280'})
                        ], className="dashboard-card text-center")
                    ], className="col-md-3"),
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-star", style={'fontSize': '2rem', 'color': '#ef4444', 'marginBottom': '1rem'}),
                            html.H3(f"{avg_score:.0f}%" if avg_score > 0 else "0%", 
                                   style={'color': '#ef4444', 'fontWeight': '700'}),
                            html.P("Average Score", style={'color': '#6b7280'})
                        ], className="dashboard-card text-center")
                    ], className="col-md-3")
                ], className="row mb-4"),
                
                # Recent Activity
                html.Div([
                    html.H4("Recent Activity", style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
                    html.Div([
                        html.Div([
                            html.Strong(f"{activity.get('course_id', '')} - {activity.get('chapter_id', '')}"),
                            html.Span(f" - Score: {activity.get('percentage', 0)}%", 
                                     style={'color': '#10b981' if activity.get('percentage', 0) >= 70 else '#ef4444'}),
                            html.Small(f" ({activity.get('created_at', '').split('T')[0]})", 
                                     style={'color': '#9ca3af', 'marginLeft': '1rem'})
                        ], style={
                            'padding': '1rem',
                            'border': '1px solid #e5e7eb',
                            'borderRadius': '8px',
                            'marginBottom': '0.5rem',
                            'background': 'white'
                        }) for activity in quiz_history[:5]
                    ] if quiz_history else [
                        html.P("No recent activity", style={'color': '#9ca3af', 'fontStyle': 'italic'})
                    ])
                ], className="dashboard-card")
            ], className="container-fluid")
        ])
    except Exception as e:
        return html.Div([
            create_navbar(user_data),
            html.Div([
                dbc.Alert([
                    html.I(className="fas fa-exclamation-triangle me-2"),
                    f"Error loading profile data: {str(e)}"
                ], color="warning")
            ], className="container-fluid")
        ])

def create_404_page():
    """Create 404 error page"""
    return html.Div([
        html.Div([
            html.I(className="fas fa-exclamation-triangle", style={
                'fontSize': '4rem', 
                'color': '#f59e0b', 
                'marginBottom': '1rem'
            }),
            html.H2("Page Not Found", style={'color': '#1f2937'}),
            html.P("The page you're looking for doesn't exist.", style={'color': '#6b7280'}),
            dcc.Link("Go to Dashboard", href="/dashboard", className="btn btn-primary")
        ], style={'textAlign': 'center', 'padding': '4rem'})
    ], className="container-fluid")

# Notification system callback
@app.callback(
    Output('notification-toast', 'children'),
    Input('notification-store', 'data'),
    prevent_initial_call=True
)
def show_notifications(notification_data):
    """Display toast notifications"""
    if not notification_data:
        return []
    
    toasts = []
    for notification in notification_data:
        if notification.get('show_toast', False):
            color = {
                'success': 'success',
                'warning': 'warning',
                'error': 'danger',
                'info': 'info'
            }.get(notification.get('type', 'info'), 'info')
            
            toast = dbc.Toast([
                html.P(notification.get('message', ''), style={'margin': 0})
            ],
            header=notification.get('title', 'Notification'),
            icon=color,
            duration=4000,
            is_open=True,
            style={'position': 'fixed', 'top': '20px', 'right': '20px', 'zIndex': 9999}
            )
            toasts.append(toast)
    
    return toasts

# Logout callback
@app.callback(
    [Output('user-session', 'data', allow_duplicate=True),
     Output('url', 'pathname', allow_duplicate=True)],
    Input('logout-btn', 'n_clicks'),
    prevent_initial_call=True
)
def logout_user(n_clicks):
    """Handle user logout"""
    if n_clicks:
        return None, '/auth/login'
    return dash.no_update, dash.no_update

# Register auth callbacks from auth.py
register_auth_callbacks(app)

if __name__ == '__main__':
    app.run(debug=True, port=8050)