# components/notifications.py - Enhanced notification system
"""
Enhanced notification system with smart reminders and workflow guidance
"""

from dash import html, callback, Input, Output, State, dcc, ALL
from dash import ctx
import dash_bootstrap_components as dbc
from database.database import DatabaseManager
from datetime import datetime, timedelta
import sqlite3
import json
import uuid


def create_simple_notification(title: str, message: str, type: str = "info") -> dbc.Alert:
    """Create a simple Bootstrap alert notification"""
    
    # Map types to Bootstrap colors
    color_map = {
        "success": "success",
        "error": "danger", 
        "warning": "warning",
        "info": "info"
    }
    
    icon_map = {
        "success": "fas fa-check-circle",
        "error": "fas fa-times-circle", 
        "warning": "fas fa-exclamation-triangle",
        "info": "fas fa-info-circle"
    }
    
    color = color_map.get(type, "info")
    icon = icon_map.get(type, "fas fa-info-circle")
    
    return dbc.Alert([
        html.I(className=f"{icon} me-2"),
        html.Strong(f"{title}: "),
        message
    ], color=color, dismissable=True, duration=4000)


def create_notifications_panel(notifications):
    """Create comprehensive notifications panel with enhanced modern styling - LOGIC UNCHANGED"""
    try:
        # Categorize notifications (same logic)
        categorized_notifications = {
            'urgent': [],
            'quiz_reminders': [],
            'achievements': [],
            'general': []
        }
        
        for n in notifications:
            notification_type = n.get('type', 'info')
            if 'quiz' in n.get('message', '').lower() and 'reminder' in n.get('title', '').lower():
                categorized_notifications['quiz_reminders'].append(n)
            elif notification_type == 'success' and ('passed' in n.get('message', '').lower() or 'unlocked' in n.get('message', '').lower()):
                categorized_notifications['achievements'].append(n)
            elif notification_type == 'error' or notification_type == 'warning':
                categorized_notifications['urgent'].append(n)
            else:
                categorized_notifications['general'].append(n)
        
        # Create notification sections with enhanced styling
        notification_sections = []
        
        # Urgent notifications (errors, warnings)
        if categorized_notifications['urgent']:
            notification_sections.append(create_notification_section(
                "Needs Attention", 
                categorized_notifications['urgent'], 
                "fas fa-exclamation-triangle",
                "#ef4444"
            ))
        
        # Quiz reminders
        if categorized_notifications['quiz_reminders']:
            notification_sections.append(create_notification_section(
                "Quiz Reminders", 
                categorized_notifications['quiz_reminders'], 
                "fas fa-clock",
                "#f59e0b"
            ))
        
        # Achievements
        if categorized_notifications['achievements']:
            notification_sections.append(create_notification_section(
                "Achievements", 
                categorized_notifications['achievements'], 
                "fas fa-trophy",
                "#10b981"
            ))
        
        # General notifications
        if categorized_notifications['general']:
            notification_sections.append(create_notification_section(
                "Updates", 
                categorized_notifications['general'], 
                "fas fa-info-circle",
                "#6366f1"
            ))
        
        if not any(categorized_notifications.values()):
            notification_sections.append(html.Div([
                # Enhanced empty state
                html.Div([
                    html.I(className="fas fa-check-circle", 
                           style={'fontSize': '3rem', 'color': '#10b981', 'marginBottom': '1rem'}),
                    html.H5("All caught up!", 
                           style={'color': '#1f2937', 'marginBottom': '0.5rem', 'fontWeight': '600'}),
                    html.P("No new notifications.", 
                          style={'color': '#6b7280', 'fontSize': '1rem', 'margin': '0'})
                ], className="empty-notifications-state")
            ], className="text-center py-5"))
        
        return html.Div([
            # Enhanced header
            html.Div([
                html.H5([
                    html.I(className="fas fa-bell me-2"),
                    "Notifications"
                ])
            ], className="notifications-header"),
            
            html.Div(notification_sections),
            
            # Enhanced action buttons
            html.Div([
                dbc.Button([
                    html.I(className="fas fa-check me-2"),
                    "Mark All Read"
                ], id="mark-all-read-btn", className="enhanced-action-btn primary me-2"),
                dbc.Button([
                    html.I(className="fas fa-trash me-2"),
                    "Clear All"
                ], id="clear-all-btn", className="enhanced-action-btn secondary")
            ], className="enhanced-action-buttons") if notifications else html.Div()
        ], className="enhanced-notifications-panel")
        
    except Exception as e:
        print(f"Error creating notifications panel: {e}")
        return html.Div("Error loading notifications", style={'color': '#ef4444'})


def format_notification_time(timestamp_str):
    """Format notification timestamp to human-readable format"""
    try:
        if not timestamp_str:
            return "Recently"
        
        timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        now = datetime.now()
        
        # Handle timezone-naive datetime
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=None)
        if now.tzinfo is None:
            now = now.replace(tzinfo=None)
        else:
            now = now.replace(tzinfo=None)
            timestamp = timestamp.replace(tzinfo=None)
        
        diff = now - timestamp
        
        if diff.days > 7:
            return timestamp.strftime("%b %d")
        elif diff.days > 0:
            return f"{diff.days}d ago"
        elif diff.seconds > 3600:
            return f"{diff.seconds // 3600}h ago"
        elif diff.seconds > 60:
            return f"{diff.seconds // 60}m ago"
        else:
            return "Just now"
    except:
        return "Recently"


def create_notification_section(title, notifications, icon, color):
    """Create enhanced section for specific notification types - LOGIC UNCHANGED"""
    notification_items = []
    
    for n in notifications:
        # Determine notification class based on type
        notification_type = n.get('type', 'info')
        type_class = f"notification-{notification_type}"
        if notification_type in ['error', 'warning']:
            type_class = "notification-urgent"
        elif notification_type == 'success':
            type_class = "notification-success"
        elif notification_type == 'warning':
            type_class = "notification-warning"
        else:
            type_class = "notification-info"
        
        # Determine if unread
        is_unread = not n.get('is_read', False)
        unread_class = "unread" if is_unread else ""
        
        notification_items.append(
            html.Div([
                html.Div([
                    # Enhanced notification icon
                    html.Div([
                        html.I(className=icon)
                    ], className="notification-icon", style={'background': f'linear-gradient(45deg, {color} 0%, {color}80 100%)'}),
                    
                    # Enhanced notification body
                    html.Div([
                        html.Div(n['title'], className="notification-title"),
                        html.Div(
                            n['message'][:80] + "..." if len(n['message']) > 80 else n['message'],
                            className="notification-message"
                        ),
                        html.Div(
                            format_notification_time(n.get('timestamp', n.get('created_at', ''))),
                            className="notification-time"
                        )
                    ], className="notification-body"),
                    
                    # Enhanced action button
                    html.Div([
                        dcc.Link([
                            html.I(className="fas fa-arrow-right me-1"),
                            "View"
                        ], href=n.get('link', '#'), 
                        className="notification-action-btn" if n.get('link') else "d-none")
                    ], className="notification-action")
                ], className="notification-content")
            ], className=f"notification-item {type_class} {unread_class}", style={'--section-color': color})
        )
    
    return html.Div([
        # Enhanced section header
        html.Div([
            html.H6([
                html.I(className=icon, style={'marginRight': '0.5rem'}),
                title
            ])
        ], className="section-header", style={'borderColor': color}),
        
        # Notification items
        html.Div(notification_items)
    ], className="notification-section")


@callback(
    Output('notification-store', 'data', allow_duplicate=True),
    Input('chapter-completion-check', 'n_intervals'),
    [State('user-session', 'data'),
     State('notification-store', 'data')],
    prevent_initial_call=True
)
def check_completed_chapters_without_quiz(n_intervals, user_data, current_notifications):
    """Check for completed chapters without quiz attempts and send notifications"""
    if not user_data:
        return current_notifications or []
    
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    notifications = current_notifications or []
    
    try:
        # Get user progress
        progress = db.get_user_progress(user_id)
        quiz_history = db.get_quiz_history(user_id) or []
        
        # Get all courses
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT course_id, title, course_data FROM courses")
            courses = cursor.fetchall()
        
        for course_id, course_title, course_data_str in courses:
            course_data = json.loads(course_data_str)
            course_progress = progress.get(course_id, {})
            
            for chapter in course_data.get('chapters', []):
                chapter_id = chapter['id']
                chapter_progress = course_progress.get(chapter_id, {})
                
                # Check if chapter is completed (all topics done)
                topics = chapter.get('topics', [])
                completed_topics = chapter_progress.get('completed_topics', [])
                is_chapter_completed = len(completed_topics) == len(topics) if topics else False
                
                # Check if quiz was attempted
                chapter_quiz_attempts = [
                    q for q in quiz_history 
                    if q.get('course_id') == course_id and q.get('chapter_id') == chapter_id
                ]
                
                # If chapter is completed but no quiz attempt, send reminder
                if is_chapter_completed and not chapter_quiz_attempts:
                    # Check if notification already exists
                    existing_notification = any(
                        n.get('course_id') == course_id and n.get('chapter_id') == chapter_id and 'quiz' in n.get('message', '').lower()
                        for n in notifications
                    )
                    
                    if not existing_notification:
                        notification = {
                            'title': 'Quiz Available!',
                            'message': f"You completed all topics in '{chapter['title']}' - Take the quiz to test your knowledge and unlock the next chapter!",
                            'type': 'info',
                            'show_toast': True,
                            'timestamp': datetime.now().isoformat(),
                            'course_id': course_id,
                            'chapter_id': chapter_id,
                            'link': f"/quiz/{course_id}_{chapter_id}",
                            'is_read': False
                        }
                        notifications.append(notification)
                        
                        # Also add to database
                        db.add_notification(
                            user_id=user_id,
                            title=notification['title'],
                            message=notification['message'],
                            notification_type='info',
                            course_id=course_id,
                            chapter_id=chapter_id
                        )
        
        return notifications
        
    except Exception as e:
        print(f"Error checking completed chapters: {e}")
        return current_notifications or []


@callback(
    Output('notification-store', 'data', allow_duplicate=True),
    Input('quiz-reminder-interval', 'n_intervals'),
    [State('user-session', 'data'),
     State('notification-store', 'data')],
    prevent_initial_call=True
)
def check_quiz_reminders(n_intervals, user_data, current_notifications):
    """Check for unattempted quizzes and send reminders"""
    if not user_data:
        return current_notifications or []
    
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    notifications = current_notifications or []
    
    try:
        # Check for chapters completed more than 1 hour ago without quiz attempts
        cutoff_time = datetime.now() - timedelta(hours=1)
        
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            
            # Get chapters where topics were marked complete but no quiz taken
            cursor.execute("""
                SELECT DISTINCT p.course_id, p.chapter_id, c.title as course_title, c.course_data
                FROM progress p
                JOIN courses c ON p.course_id = c.course_id
                WHERE p.user_id = ? 
                AND p.updated_at < ?
                AND NOT EXISTS (
                    SELECT 1 FROM quiz_results qr 
                    WHERE qr.user_id = p.user_id 
                    AND qr.course_id = p.course_id 
                    AND qr.chapter_id = p.chapter_id
                )
            """, (user_id, cutoff_time.isoformat()))
            
            results = cursor.fetchall()
            
            for course_id, chapter_id, course_title, course_data_str in results:
                course_data = json.loads(course_data_str)
                chapter = next((ch for ch in course_data.get('chapters', []) if ch['id'] == chapter_id), None)
                
                if chapter:
                    # Check if all topics are completed
                    progress_data = db.get_user_progress(user_id)
                    chapter_progress = progress_data.get(course_id, {}).get(chapter_id, {})
                    completed_topics = chapter_progress.get('completed_topics', [])
                    total_topics = len(chapter.get('topics', []))
                    
                    if len(completed_topics) == total_topics and total_topics > 0:
                        # Check if reminder notification already exists
                        existing_reminder = any(
                            n.get('course_id') == course_id and 
                            n.get('chapter_id') == chapter_id and 
                            'quiz' in n.get('message', '').lower()
                            for n in notifications
                        )
                        
                        if not existing_reminder:
                            notification = {
                                'title': 'Quiz Reminder',
                                'message': f"Ready to test your knowledge? Take the quiz for '{chapter['title']}' to unlock the next chapter!",
                                'type': 'warning',
                                'show_toast': True,
                                'timestamp': datetime.now().isoformat(),
                                'course_id': course_id,
                                'chapter_id': chapter_id,
                                'link': f"/quiz/{course_id}_{chapter_id}",
                                'is_read': False
                            }
                            notifications.append(notification)
                            
                            # Add to database
                            db.add_notification(
                                user_id=user_id,
                                title=notification['title'],
                                message=notification['message'],
                                notification_type='warning',
                                course_id=course_id,
                                chapter_id=chapter_id
                            )
        
        return notifications
        
    except Exception as e:
        print(f"Error checking quiz reminders: {e}")
        return current_notifications or []


@callback(
    Output('notification-store', 'data', allow_duplicate=True),
    [Input('mark-all-read-btn', 'n_clicks'),
     Input('clear-all-btn', 'n_clicks')],
    [State('user-session', 'data'),
     State('notification-store', 'data')],
    prevent_initial_call=True
)
def handle_notification_actions(mark_read_clicks, clear_clicks, user_data, current_notifications):
    """Handle mark all read and clear all notifications"""
    if not user_data:
        return current_notifications or []
    
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    
    try:
        if ctx.triggered_id == 'mark-all-read-btn' and mark_read_clicks:
            with sqlite3.connect(db.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("UPDATE notifications SET is_read = TRUE WHERE user_id = ?", (user_id,))
                conn.commit()
            return [{**n, 'is_read': True} for n in (current_notifications or [])]
        
        if ctx.triggered_id == 'clear-all-btn' and clear_clicks:
            with sqlite3.connect(db.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM notifications WHERE user_id = ?", (user_id,))
                conn.commit()
            return []
        
        return current_notifications or []
        
    except Exception as e:
        print(f"Error handling notification actions: {e}")
        return current_notifications or []


@callback(
    Output('notification-store', 'data', allow_duplicate=True),
    Input('achievement-check-interval', 'n_intervals'),
    [State('user-session', 'data'),
     State('notification-store', 'data')],
    prevent_initial_call=True
)
def check_achievements(n_intervals, user_data, current_notifications):
    """Check for achievements and milestones to celebrate user progress"""
    if not user_data:
        return current_notifications or []
    
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    notifications = current_notifications or []
    
    try:
        # Get user progress and quiz history
        progress = db.get_user_progress(user_id)
        quiz_history = db.get_quiz_history(user_id) or []
        
        # Check for achievements
        achievements_to_add = []
        
        # First quiz completion
        if len(quiz_history) == 1 and not any('first quiz' in n.get('message', '').lower() for n in notifications):
            achievements_to_add.append({
                'title': 'First Quiz Completed!',
                'message': 'Congratulations on completing your first quiz! Keep up the momentum.',
                'type': 'success'
            })
        
        # Streak achievements (multiple chapters completed)
        if len(quiz_history) >= 3:
            passed_quizzes = [q for q in quiz_history if q.get('percentage', 0) >= 70]
            if len(passed_quizzes) >= 3 and not any('quiz streak' in n.get('message', '').lower() for n in notifications):
                achievements_to_add.append({
                    'title': 'Quiz Streak!',
                    'message': f'Amazing! You\'ve passed {len(passed_quizzes)} quizzes. You\'re on fire!',
                    'type': 'success'
                })
        
        # Perfect score achievement
        perfect_scores = [q for q in quiz_history if q.get('percentage', 0) == 100]
        if perfect_scores and not any('perfect score' in n.get('message', '').lower() for n in notifications):
            achievements_to_add.append({
                'title': 'Perfect Score!',
                'message': 'Outstanding! You achieved a perfect score on a quiz. Excellent mastery!',
                'type': 'success'
            })
        
        # Add achievements to notifications
        for achievement in achievements_to_add:
            notification = {
                **achievement,
                'show_toast': True,
                'timestamp': datetime.now().isoformat(),
                'is_read': False
            }
            notifications.append(notification)
            
            # Add to database
            db.add_notification(
                user_id=user_id,
                title=notification['title'],
                message=notification['message'],
                notification_type=notification['type']
            )
        
        return notifications
        
    except Exception as e:
        print(f"Error checking achievements: {e}")
        return current_notifications or []


def create_toast_notification(title, message, notification_type):
    """Create enhanced toast notification with modern styling - LOGIC UNCHANGED"""
    icon_class = {
        'success': 'fas fa-check-circle',
        'warning': 'fas fa-exclamation-triangle',
        'error': 'fas fa-times-circle',
        'info': 'fas fa-info-circle'
    }.get(notification_type, 'fas fa-info-circle')
    
    color = {
        'success': '#10b981',
        'warning': '#f59e0b',
        'error': '#ef4444',
        'info': '#6366f1'
    }.get(notification_type, '#3b82f6')
    
    unique_id = str(uuid.uuid4())
    
    return html.Div([
        dbc.Toast(
            [
                html.Div([
                    html.Div([
                        html.I(className=icon_class)
                    ], className="toast-icon", style={'--toast-color': color}),
                    html.Div([
                        html.Div(title, className="toast-title"),
                        html.P(message, className="toast-message")
                    ], className="toast-content")
                ], className="d-flex align-items-start")
            ],
            header=None,
            id=f"enhanced-toast-{unique_id}",
            dismissable=True,
            className="enhanced-toast",
            style={'--toast-color': color}
        )
    ])


def create_smart_study_reminder():
    """Create intelligent study reminder component"""
    return html.Div([
        dcc.Interval(
            id='chapter-completion-check',
            interval=30*1000,  # Check every 30 seconds
            n_intervals=0
        ),
        dcc.Interval(
            id='quiz-reminder-interval',
            interval=60*1000,  # Check every minute
            n_intervals=0
        ),
        dcc.Interval(
            id='achievement-check-interval',
            interval=120*1000,  # Check every 2 minutes
            n_intervals=0
        )
    ])


def create_progress_nudge_modal(user_id, incomplete_chapters):
    """Create enhanced progress nudge modal with modern styling - LOGIC UNCHANGED"""
    if not incomplete_chapters:
        return html.Div()
    
    return html.Div([
        dbc.Modal([
            dbc.ModalHeader([
                dbc.ModalTitle([
                    html.I(className="fas fa-graduation-cap me-2"),
                    "Continue Your Learning Journey"
                ])
            ], className="modal-header"),
            dbc.ModalBody([
                html.P("We noticed you have some chapters ready for quizzes:", 
                      style={'color': '#6b7280', 'marginBottom': '1rem', 'fontSize': '1.1rem'}),
                html.Div([
                    html.Div([
                        html.Strong(f"{ch['course_title']}: {ch['chapter_title']}", 
                                   style={'color': '#374151', 'fontSize': '1rem'}),
                        html.Br(),
                        html.Small("All topics completed - quiz available", 
                                  style={'color': '#6b7280', 'fontWeight': '500'})
                    ], className="chapter-item")
                    for ch in incomplete_chapters[:3]
                ], className="chapter-list"),
                html.P("Taking quizzes helps reinforce your learning and unlocks new content!", 
                      style={'color': '#6366f1', 'fontWeight': '600', 'marginTop': '1rem', 'fontSize': '1.1rem'})
            ], className="modal-body"),
            dbc.ModalFooter([
                dbc.Button("Maybe Later", id="dismiss-nudge-modal", 
                          className="enhanced-modal-btn secondary"),
                dbc.Button([
                    html.I(className="fas fa-play me-2"),
                    "Take Quiz Now"
                ], id="take-quiz-from-modal", className="enhanced-modal-btn primary")
            ], className="modal-footer")
        ], id="progress-nudge-modal", is_open=False, centered=True, className="enhanced-modal")
    ])


@callback(
    Output('progress-nudge-modal', 'is_open'),
    [Input('show-progress-nudge', 'n_clicks'),
     Input('dismiss-nudge-modal', 'n_clicks'),
     Input('take-quiz-from-modal', 'n_clicks')],
    State('progress-nudge-modal', 'is_open'),
    prevent_initial_call=True
)
def toggle_progress_nudge_modal(show_clicks, dismiss_clicks, take_quiz_clicks, is_open):
    """Toggle progress nudge modal"""
    
    if ctx.triggered_id == 'show-progress-nudge' and show_clicks:
        return True
    elif ctx.triggered_id in ['dismiss-nudge-modal', 'take-quiz-from-modal']:
        return False
    
    return is_open


def create_learning_analytics_notification(user_data):
    """Create enhanced learning analytics with modern styling - LOGIC UNCHANGED"""
    if not user_data:
        return html.Div()
    
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    
    try:
        # Get learning analytics (same logic)
        quiz_history = db.get_quiz_history(user_id) or []
        progress = db.get_user_progress(user_id) or {}
        
        # Calculate learning metrics (same logic)
        total_quizzes = len(quiz_history)
        passed_quizzes = len([q for q in quiz_history if q.get('percentage', 0) >= 70])
        average_score = sum(q.get('percentage', 0) for q in quiz_history) / len(quiz_history) if quiz_history else 0
        
        # Get active courses count
        active_courses = len(progress.keys())
        
        # Generate insights (same logic)
        insights = []
        
        if total_quizzes == 0:
            insights.append({
                'type': 'info',
                'message': 'Take your first quiz to start tracking your progress!',
                'action': 'Browse Courses',
                'link': '/courses'
            })
        elif average_score >= 85:
            insights.append({
                'type': 'success',
                'message': f'Outstanding! Your average score is {average_score:.0f}%. Consider advanced topics.',
                'action': 'Explore Advanced',
                'link': '/courses'
            })
        elif average_score >= 70:
            insights.append({
                'type': 'info',
                'message': f'Good progress! Average score: {average_score:.0f}%. Keep building your skills.',
                'action': 'Continue Learning',
                'link': '/courses'
            })
        else:
            insights.append({
                'type': 'warning',
                'message': f'Focus on fundamentals. Current average: {average_score:.0f}%. Review materials carefully.',
                'action': 'Study Tips',
                'link': '/help'
            })
        
        if active_courses > 1:
            insights.append({
                'type': 'info',
                'message': f'You\'re enrolled in {active_courses} courses. Focus on completing one at a time for better results.',
                'action': 'Manage Courses',
                'link': '/courses'
            })
        
        return html.Div([
            # Enhanced header
            html.Div([
                html.H6([
                    html.I(className="fas fa-chart-line me-2"),
                    "Learning Analytics"
                ])
            ], className="analytics-header"),
            
            # Enhanced stats cards
            html.Div([
                html.Div([
                    html.Div(str(total_quizzes), className="stat-number", style={'color': '#6366f1'}),
                    html.P("Quizzes Taken", className="stat-label")
                ], className="stat-card quizzes"),
                
                html.Div([
                    html.Div(f"{average_score:.0f}%", className="stat-number", style={'color': '#10b981'}),
                    html.P("Average Score", className="stat-label")
                ], className="stat-card score"),
                
                html.Div([
                    html.Div(str(passed_quizzes), className="stat-number", style={'color': '#f59e0b'}),
                    html.P("Passed", className="stat-label")
                ], className="stat-card passed")
            ], className="stats-grid"),
            
            # Enhanced insights
            html.Div([
                html.Div([
                    html.Div([
                        html.I(className="fas fa-lightbulb", 
                               style={'color': '#ffffff', 'backgroundColor': insight['type'] == 'success' and '#10b981' or insight['type'] == 'warning' and '#f59e0b' or '#6366f1'}),
                    ], className="insight-icon"),
                    html.Div([
                        html.Div(insight['message'], className="insight-message"),
                        dcc.Link(insight['action'], href=insight['link'], className="insight-action")
                    ], className="insight-content")
                ], className="insight-item")
                for insight in insights
            ], className="insights-list")
        ], className="enhanced-analytics-panel")
        
    except Exception as e:
        print(f"Error creating learning analytics: {e}")
        return html.Div()


def create_workflow_guidance_banner(current_page, user_data):
    """Create enhanced workflow guidance with modern styling - LOGIC UNCHANGED"""
    if not user_data:
        return html.Div()
    
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    
    try:
        # Get current progress (same logic)
        progress = db.get_user_progress(user_id)
        quiz_history = db.get_quiz_history(user_id) or []
        
        guidance_message = None
        guidance_type = "info"
        guidance_action = None
        
        # Same logic for determining guidance...
        if current_page.startswith('/chapter/'):
            chapter_id = current_page.split('/')[-1]
            course_id, chapter_num = chapter_id.rsplit('_', 1)
            
            chapter_progress = progress.get(course_id, {}).get(chapter_num, {})
            completed_topics = chapter_progress.get('completed_topics', [])
            
            with sqlite3.connect(db.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
                result = cursor.fetchone()
                if result:
                    course_data = json.loads(result[0])
                    chapter = next((ch for ch in course_data['chapters'] if ch['id'] == chapter_num), None)
                    if chapter:
                        total_topics = len(chapter.get('topics', []))
                        
                        if len(completed_topics) == total_topics and total_topics > 0:
                            quiz_attempts = [q for q in quiz_history if q.get('course_id') == course_id and q.get('chapter_id') == chapter_num]
                            if not quiz_attempts:
                                guidance_message = "Great! You've completed all topics. Ready to test your knowledge with a quiz?"
                                guidance_type = "success"
                                guidance_action = {
                                    'text': 'Take Quiz',
                                    'link': f'/quiz/{chapter_id}',
                                    'icon': 'fas fa-play'
                                }
                        elif len(completed_topics) > 0:
                            progress_percent = (len(completed_topics) / total_topics * 100) if total_topics > 0 else 0
                            guidance_message = f"You're {progress_percent:.0f}% through this chapter. Keep reading to unlock the quiz!"
                            guidance_type = "info"
        
        elif current_page.startswith('/quiz/'):
            guidance_message = "Take your time and read each question carefully. You can do this!"
            guidance_type = "info"
        
        elif current_page == '/courses':
            if not quiz_history:
                guidance_message = "Welcome! Start with any course and begin your learning journey."
                guidance_type = "info"
            else:
                incomplete_count = 0
                for course_id, course_progress in progress.items():
                    for chapter_id, chapter_data in course_progress.items():
                        completed_topics = chapter_data.get('completed_topics', [])
                        if completed_topics and not any(q.get('course_id') == course_id and q.get('chapter_id') == chapter_id for q in quiz_history):
                            incomplete_count += 1
                
                if incomplete_count > 0:
                    guidance_message = f"You have {incomplete_count} chapter(s) ready for quizzes. Complete them to unlock more content!"
                    guidance_type = "warning"
        
        if guidance_message:
            color_map = {
                'success': '#10b981',
                'info': '#6366f1',
                'warning': '#f59e0b',
                'error': '#ef4444'
            }
            
            banner_color = color_map.get(guidance_type, '#6366f1')
            
            return html.Div([
                html.Div([
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-compass")
                        ], className="guidance-icon", style={'--banner-color': banner_color}),
                        html.Span(guidance_message)
                    ], className="guidance-message"),
                    
                    guidance_action and dcc.Link([
                        html.I(className=guidance_action['icon']),
                        guidance_action['text']
                    ], href=guidance_action['link'], className="guidance-action-btn") or html.Div()
                ], className="guidance-content")
            ], className="enhanced-guidance-banner", style={'--banner-color': banner_color})
        
        return html.Div()
        
    except Exception as e:
        print(f"Error creating workflow guidance: {e}")
        return html.Div()