# app/profile.py
import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import pandas as pd
from database.database import DatabaseManager

def create_profile_page(user_data):
    """Create comprehensive user profile page"""
    db = DatabaseManager()
    user_id = user_data['user_id']
    
    # Fetch real data
    progress = db.get_user_progress(user_id)
    quiz_history = db.get_quiz_history(user_id)
    
    # Compute stats
    total_xp = sum(q['score'] for q in quiz_history) * 10  # Example XP calculation
    total_study_hours = sum(q['time_taken'] for q in quiz_history) / 3600 if quiz_history else 0
    certificates_earned = len([q for q in quiz_history if q['percentage'] >= 70])
    
    user_profile = {
        'name': user_data['name'],
        'email': user_data['email'],
        'join_date': user_data['created_at'],
        'level': 'Advanced Learner' if total_xp > 2000 else 'Intermediate' if total_xp > 1000 else 'Beginner',
        'total_xp': total_xp,
        'current_streak': 7,  # Placeholder
        'longest_streak': 23,  # Placeholder
        'total_study_hours': total_study_hours,
        'courses_completed': sum(1 for p in progress.values() if all(ch['is_completed'] for ch in p.values())),
        'certificates_earned': certificates_earned
    }
    
    return html.Div([
        html.Div([
            create_profile_header(user_profile),
            html.Div([
                html.Div([
                    create_skill_radar_chart(user_data['competencies']),
                    create_learning_timeline(quiz_history)
                ], className="col-lg-8"),
                html.Div([
                    create_achievement_showcase(),
                    create_profile_settings()
                ], className="col-lg-4")
            ], className="row mt-4")
        ], className="container-fluid")
    ], className="enhanced-profile-container")


def create_profile_header(user_data):
    """Create profile header with avatar and key stats"""
    # Calculate level progress
    current_level_xp = (user_data['total_xp'] // 1000) * 1000
    next_level_xp = current_level_xp + 1000
    progress_percentage = ((user_data['total_xp'] - current_level_xp) / 1000) * 100
    
    return html.Div([
        html.Div([
            html.Div([
                html.Img(
                    id="profile-avatar",
                    src=f"https://ui-avatars.com/api/?name={user_data['name']}&background=6366f1&color=fff&size=140&font-size=0.4",
                    className="profile-avatar"
                ),
                html.Button(
                    html.I(className="fas fa-camera"),
                    id="change-avatar-btn",
                    className="avatar-change-btn"
                )
            ], className="profile-avatar-container"),
            
            html.Div([
                html.H1(user_data['name'], className="profile-name"),
                html.P(user_data['level'], className="profile-level"),
                
                # Level progress indicator
                html.Div([
                    html.Div([
                        html.Span("Level Progress", className="level-current"),
                        html.Span(f"{user_data['total_xp']} / {next_level_xp} XP", className="level-next")
                    ], className="level-info"),
                    html.Div([
                        html.Div(className="progress-fill", style={'width': f'{progress_percentage}%'})
                    ], className="progress-indicator")
                ])
            ], className="profile-info")
        ], className="profile-header-content"),
        
        # Enhanced stats grid
        html.Div([
            create_profile_stat("XP Points", f"{user_data['total_xp']:,}", "fas fa-star"),
            create_profile_stat("Study Hours", f"{user_data['total_study_hours']:.1f}h", "fas fa-clock"),
            create_profile_stat("Current Streak", f"{user_data['current_streak']} days", "fas fa-fire"),
            create_profile_stat("Certificates", str(user_data['certificates_earned']), "fas fa-certificate")
        ], className="profile-stats-grid")
    ], className="profile-header")
], className="profile-card")

def create_profile_stat(title, value, icon):
    """Create profile stat card"""
    return html.Div([
        html.I(className=icon, className="stat-icon"),
        html.H4(value, className="stat-value"),
        html.P(title, className="stat-label")
    ], className="profile-stat-card")

def create_skill_radar_chart(competencies):
    """Create radar chart for skills"""
    fig = go.Figure(data=[
        go.Scatterpolar(
            r=list(competencies.values()),
            theta=list(competencies.keys()),
            fill='toself',
            marker=dict(color='#6366f1'),
            line=dict(color='#6366f1', width=3)
        )
    ])
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, 
                range=[0, 100],
                gridcolor='#f1f5f9',
                linecolor='#e2e8f0'
            ),
            angularaxis=dict(
                gridcolor='#f1f5f9',
                linecolor='#e2e8f0'
            )
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        font=dict(size=12, color='#374151')
    )
    
    return html.Div([
        html.H4("Skill Breakdown", className="content-card-title"),
        dcc.Graph(figure=fig, config={'displayModeBar': False})
    ], className="content-card")

def create_learning_timeline(quiz_history):
    """Create learning timeline"""
    timeline_items = []
    for h in quiz_history[:5]:
        timeline_items.append(
            html.Div([
                html.Span(h['created_at'], className="timeline-date"),
                html.P(f"Completed {h['course_id']} - {h['chapter_id']} with {h['percentage']}%", 
                      className="timeline-content"),
                html.Span("Quiz", className="timeline-type")
            ], className="timeline-item")
        )
    
    return html.Div([
        html.H4("Learning Timeline", className="content-card-title"),
        html.Div(timeline_items, className="timeline-container")
    ], className="content-card")

def create_achievement_showcase():
    """Create achievements showcase"""
    achievements = [
        {'title': 'First Quiz Passed', 'description': 'Completed your first quiz', 'icon': 'fas fa-medal', 'color': '#f59e0b', 'earned': True, 'date': '2025-01-15'},
        {'title': 'Week Streak', 'description': 'Maintained a 7-day study streak', 'icon': 'fas fa-fire', 'color': '#ef4444', 'earned': True, 'date': '2025-02-01'},
        {'title': 'Python Expert', 'description': 'Mastered Python basics', 'icon': 'fab fa-python', 'color': '#3b82f6', 'earned': False, 'date': ''},
        {'title': 'Data Scientist', 'description': 'Completed Data Science course', 'icon': 'fas fa-chart-bar', 'color': '#10b981', 'earned': False, 'date': ''}
    ]
    
    achievement_cards = []
    for achievement in achievements:
        earned_class = "earned" if achievement['earned'] else "not-earned"
        date_class = "earned" if achievement['earned'] else "not-earned"
        
        card = html.Div([
            html.I(
                className=f"{achievement['icon']} achievement-icon",
                style={'color': achievement['color']}
            ),
            html.H6(achievement['title'], className="achievement-title"),
            html.P(achievement['description'], className="achievement-description"),
            html.Small(
                f"Earned {achievement['date']}" if achievement['earned'] else "Not yet earned",
                className=f"achievement-date {date_class}"
            )
        ], className=f"achievement-card {earned_class}", 
           style={'--achievement-color': achievement['color']})
        
        achievement_cards.append(card)
    
    return html.Div([
        html.H4("Achievements", className="content-card-title"),
        html.Div(achievement_cards, className="achievement-grid")
    ], className="content-card")

def create_profile_settings():
    """Create profile settings and customization panel"""
    return html.Div([
        html.H4("Profile Settings", className="content-card-title"),
        html.Div([
            html.Div([
                html.H6("Notifications", className="settings-label"),
                dbc.Checklist(
                    options=[
                        {"label": "Quiz reminders", "value": "quiz_reminders"},
                        {"label": "Achievement alerts", "value": "achievements"},
                        {"label": "Weekly progress reports", "value": "reports"},
                        {"label": "Course recommendations", "value": "recommendations"}
                    ],
                    value=["quiz_reminders", "achievements", "reports"],
                    id="notification-settings",
                    style={'marginBottom': '1.5rem'}
                )
            ], className="settings-section"),
            
            html.Div([
                html.H6("Study Preferences", className="settings-label"),
                html.Div([
                    html.Label("Daily Study Goal", style={'marginBottom': '0.5rem', 'fontWeight': '500'}),
                    dcc.Slider(
                        id="study-goal-slider",
                        min=15,
                        max=180,
                        step=15,
                        value=60,
                        marks={15: '15min', 60: '1hr', 120: '2hrs', 180: '3hrs'},
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], style={'marginBottom': '1.5rem'}),
                html.Div([
                    html.Label("Preferred Difficulty", style={'marginBottom': '0.5rem', 'fontWeight': '500'}),
                    dbc.Select(
                        id="difficulty-preference",
                        options=[
                            {"label": "Beginner", "value": "beginner"},
                            {"label": "Intermediate", "value": "intermediate"},
                            {"label": "Advanced", "value": "advanced"},
                            {"label": "Mixed", "value": "mixed"}
                        ],
                        value="intermediate"
                    )
                ])
            ], className="settings-section"),
            
            html.Div([
                dbc.Button("Save Changes", color="primary", className="enhanced-button me-3"),
                dbc.Button("Reset Progress", color="outline-secondary", size="sm", className="enhanced-button")
            ], style={'marginTop': '2rem'})
        ])
    ], className="content-card")

@callback(
    Output("profile-avatar", "src"),
    Input("change-avatar-btn", "n_clicks"),
    prevent_initial_call=True
)
def change_avatar(n_clicks):
    """Handle avatar change"""
    if n_clicks:
        return "https://ui-avatars.com/api/?name=John+Doe&background=10b981&color=fff&size=140&font-size=0.4"
    return dash.no_update