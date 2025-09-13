# utils/auth.py - Fixed callbacks
import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
from datetime import datetime
import uuid

def create_auth_layout():
    """Create authentication layout with enhanced background and animations"""
    return html.Div([
        # Animated background elements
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
        
        dcc.Location(id='url', refresh=False),
        html.Div(id='auth-content', className="auth-container", style={'position': 'relative', 'zIndex': '2'})
    ], className="d-flex align-items-center justify-content-center", style={
        'minHeight': '100vh',
        'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%)',
        'padding': '2rem',
        'position': 'relative'
    })

def create_login_form():
    """Create modern, animated login form"""
    return html.Div([
        html.Div([
            # Animated logo section
            html.Div([
                html.Div([
                    html.I(className="fas fa-brain", style={
                        'fontSize': '3rem', 
                        'color': '#667eea',
                        'marginBottom': '1rem',
                        'animation': 'pulse 2s infinite'
                    }),
                    html.H2("Welcome Back!", style={
                        'color': '#1f2937',
                        'fontWeight': '700',
                        'marginBottom': '0.5rem',
                        'textAlign': 'center'
                    }),
                    html.P("Sign in to continue your learning journey", style={
                        'color': '#6b7280',
                        'marginBottom': '2rem',
                        'textAlign': 'center',
                        'fontSize': '1.1rem'
                    })
                ], style={'textAlign': 'center', 'marginBottom': '2rem'})
            ]),
            
            dbc.Form([
                html.Div([
                    dbc.Label("Email", style={
                        'fontWeight': '600', 
                        'color': '#374151',
                        'marginBottom': '0.5rem',
                        'fontSize': '0.95rem'
                    }),
                    dbc.Input(
                        id="login-email", 
                        type="email", 
                        placeholder="Enter your email address", 
                        className="modern-input",
                        style={
                            'borderRadius': '12px',
                            'border': '2px solid #e5e7eb',
                            'padding': '0.875rem 1rem',
                            'fontSize': '1rem',
                            'transition': 'all 0.3s ease',
                            'background': '#f9fafb'
                        }
                    )
                ], className="mb-3"),
                
                html.Div([
                    dbc.Label("Password", style={
                        'fontWeight': '600', 
                        'color': '#374151',
                        'marginBottom': '0.5rem',
                        'fontSize': '0.95rem'
                    }),
                    dbc.Input(
                        id="login-password", 
                        type="password", 
                        placeholder="Enter your password", 
                        className="modern-input",
                        style={
                            'borderRadius': '12px',
                            'border': '2px solid #e5e7eb',
                            'padding': '0.875rem 1rem',
                            'fontSize': '1rem',
                            'transition': 'all 0.3s ease',
                            'background': '#f9fafb'
                        }
                    )
                ], className="mb-4"),
                
                html.Div([
                    dbc.Button(
                        "Sign In", 
                        id="login-submit", 
                        className="modern-btn-primary w-100 mb-3",
                        style={
                            'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
                            'border': 'none',
                            'borderRadius': '12px',
                            'padding': '0.875rem',
                            'fontSize': '1rem',
                            'fontWeight': '600',
                            'color': 'white',
                            'transition': 'all 0.3s ease',
                            'boxShadow': '0 4px 15px rgba(102, 126, 234, 0.4)'
                        }
                    ),
                    html.Div([
                        html.Span("Don't have an account? ", style={'color': '#6b7280'}),
                        dcc.Link(
                            "Create one here", 
                            href="/auth/register",
                            style={
                                'color': '#667eea',
                                'textDecoration': 'none',
                                'fontWeight': '600'
                            }
                        )
                    ], style={'textAlign': 'center'})
                ])
            ]),
            html.Div(id="login-error", className="error-message", style={
                'color': '#ef4444', 
                'textAlign': 'center', 
                'marginTop': '1rem',
                'fontWeight': '500'
            })
        ], className="auth-card", style={
            'maxWidth': '420px',
            'width': '100%',
            'background': 'rgba(255, 255, 255, 0.95)',
            'backdropFilter': 'blur(20px)',
            'borderRadius': '20px',
            'padding': '3rem 2.5rem',
            'boxShadow': '0 20px 40px rgba(0, 0, 0, 0.15)',
            'border': '1px solid rgba(255, 255, 255, 0.2)',
            'animation': 'slideUp 0.6s ease-out'
        })
    ], className="d-flex justify-content-center align-items-center", style={'minHeight': '100vh'})

def create_register_form():
    """Create modern, animated registration form"""
    return html.Div([
        html.Div([
            # Animated logo section
            html.Div([
                html.Div([
                    html.I(className="fas fa-graduation-cap", style={
                        'fontSize': '3rem', 
                        'color': '#667eea',
                        'marginBottom': '1rem',
                        'animation': 'bounce 2s infinite'
                    }),
                    html.H2("Join Our Community!", style={
                        'color': '#1f2937',
                        'fontWeight': '700',
                        'marginBottom': '0.5rem',
                        'textAlign': 'center'
                    }),
                    html.P("Start your personalized learning journey today", style={
                        'color': '#6b7280',
                        'marginBottom': '2rem',
                        'textAlign': 'center',
                        'fontSize': '1.1rem'
                    })
                ], style={'textAlign': 'center', 'marginBottom': '2rem'})
            ]),
            
            dbc.Form([
                html.Div([
                    dbc.Label("Full Name", style={
                        'fontWeight': '600', 
                        'color': '#374151',
                        'marginBottom': '0.5rem',
                        'fontSize': '0.95rem'
                    }),
                    dbc.Input(
                        id="register-name", 
                        type="text", 
                        placeholder="Enter your full name", 
                        className="modern-input",
                        style={
                            'borderRadius': '12px',
                            'border': '2px solid #e5e7eb',
                            'padding': '0.875rem 1rem',
                            'fontSize': '1rem',
                            'transition': 'all 0.3s ease',
                            'background': '#f9fafb'
                        }
                    )
                ], className="mb-3"),
                
                html.Div([
                    dbc.Label("Email", style={
                        'fontWeight': '600', 
                        'color': '#374151',
                        'marginBottom': '0.5rem',
                        'fontSize': '0.95rem'
                    }),
                    dbc.Input(
                        id="register-email", 
                        type="email", 
                        placeholder="Enter your email address", 
                        className="modern-input",
                        style={
                            'borderRadius': '12px',
                            'border': '2px solid #e5e7eb',
                            'padding': '0.875rem 1rem',
                            'fontSize': '1rem',
                            'transition': 'all 0.3s ease',
                            'background': '#f9fafb'
                        }
                    )
                ], className="mb-3"),
                
                html.Div([
                    dbc.Label("Password", style={
                        'fontWeight': '600', 
                        'color': '#374151',
                        'marginBottom': '0.5rem',
                        'fontSize': '0.95rem'
                    }),
                    dbc.Input(
                        id="register-password", 
                        type="password", 
                        placeholder="Create a secure password", 
                        className="modern-input",
                        style={
                            'borderRadius': '12px',
                            'border': '2px solid #e5e7eb',
                            'padding': '0.875rem 1rem',
                            'fontSize': '1rem',
                            'transition': 'all 0.3s ease',
                            'background': '#f9fafb'
                        }
                    )
                ], className="mb-4"),
                
                html.Div([
                    dbc.Button(
                        [
                            html.I(className="fas fa-user-plus", style={'marginRight': '0.5rem'}),
                            "Create Account"
                        ], 
                        id="register-submit", 
                        className="modern-btn-primary w-100 mb-3",
                        style={
                            'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
                            'border': 'none',
                            'borderRadius': '12px',
                            'padding': '0.875rem',
                            'fontSize': '1rem',
                            'fontWeight': '600',
                            'color': 'white',
                            'transition': 'all 0.3s ease',
                            'boxShadow': '0 4px 15px rgba(102, 126, 234, 0.4)'
                        }
                    ),
                    html.Div([
                        html.Span("Already have an account? ", style={'color': '#6b7280'}),
                        dcc.Link(
                            "Sign in here", 
                            href="/auth/login",
                            style={
                                'color': '#667eea',
                                'textDecoration': 'none',
                                'fontWeight': '600'
                            }
                        )
                    ], style={'textAlign': 'center'})
                ])
            ]),
            html.Div(id="register-error", className="error-message", style={
                'color': '#ef4444', 
                'textAlign': 'center', 
                'marginTop': '1rem',
                'fontWeight': '500'
            })
        ], className="auth-card", style={
            'maxWidth': '420px',
            'width': '100%',
            'background': 'rgba(255, 255, 255, 0.95)',
            'backdropFilter': 'blur(20px)',
            'borderRadius': '20px',
            'padding': '3rem 2.5rem',
            'boxShadow': '0 20px 40px rgba(0, 0, 0, 0.15)',
            'border': '1px solid rgba(255, 255, 255, 0.2)',
            'animation': 'slideUp 0.6s ease-out'
        })
    ], className="d-flex justify-content-center align-items-center", style={'minHeight': '100vh'})

# These callbacks will be registered by the main app
def register_auth_callbacks(app):
    """Register authentication callbacks with the main app"""
    from database.database import DatabaseManager
    
    @app.callback(
    [Output('login-error', 'children'),
     Output('url', 'pathname', allow_duplicate=True),
     Output('user-session', 'data', allow_duplicate=True)],
    Input('login-submit', 'n_clicks'),
    [State('login-email', 'value'),
     State('login-password', 'value')],
    prevent_initial_call=True
)
    def handle_login(n_clicks, email, password):
        """Handle login form submission"""
        db_manager = DatabaseManager()
        if not n_clicks or not email or not password:
            return "Please fill in all fields", dash.no_update, dash.no_update

        user = db_manager.validate_user(email, password)
        if user:
            session_data = {
            'user_id': user['user_id'],
            'name': user['name'],
            'email': user['email'],
            'learning_style': user['learning_style'],
            'avatar': user['avatar'],
            'created_at': user['created_at'],
            'courses_enrolled': user.get('courses_enrolled', []),
            'quiz_history': db_manager.get_quiz_history(user['user_id']),
            'achievements': user.get('achievements', []),
            'competencies': user.get('profile_data', {}) if user.get('profile_data') else {
                'Python Programming': 0,
                'Data Science': 0,
                'Machine Learning': 0,
                'Web Development': 0,
                'Cybersecurity': 0
            },
            'is_authenticated': True  
        }
            return "", "/dashboard", session_data
        return "Invalid email or password", dash.no_update, dash.no_update

    @app.callback(
    [Output('register-error', 'children'),
     Output('url', 'pathname', allow_duplicate=True),
     Output('user-session', 'data', allow_duplicate=True)],
    Input('register-submit', 'n_clicks'),
    [State('register-name', 'value'),
     State('register-email', 'value'),
     State('register-password', 'value')],
    prevent_initial_call=True
)
    def handle_registration(n_clicks, name, email, password):
        """Handle registration form submission"""
        db_manager = DatabaseManager()
        if not n_clicks or not name or not email or not password:
            return "Please fill in all fields", dash.no_update, dash.no_update

        if db_manager.user_exists(email):
            return "Email already registered", dash.no_update, dash.no_update

        user_id = str(uuid.uuid4())
        session_data = {
        'user_id': user_id,
        'name': name,
        'email': email,
        'learning_style': 'visual',
        'avatar': '👨‍🎓',
        'created_at': datetime.now().isoformat(),
        'courses_enrolled': [],
        'quiz_history': [],
        'achievements': [],
        'competencies': {
            'Python Programming': 0,
            'Data Science': 0,
            'Machine Learning': 0,
            'Web Development': 0,
            'Cybersecurity': 0
        },
        'is_authenticated': True  # Add this line
    }
        if db_manager.create_user(session_data, password):
            return "", "/dashboard", session_data
        return "Error creating user", dash.no_update, dash.no_update