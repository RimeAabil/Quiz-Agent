"""
Enhanced Chapter Content Component with FIXED content parsing and locked chapters logic
Fixes the parsing bug where only first subsection was being displayed
Implements proper chapter unlocking based on 70% score requirement
"""

import dash
from dash import ctx
from dash import dcc, html, callback, Input, Output, State, ALL, MATCH
import dash_bootstrap_components as dbc
from database.database import DatabaseManager
import json
import sqlite3
from datetime import datetime
from ai_workflow import generate_quiz
import re
import markdown
from components.notifications import create_toast_notification
from components.notifications import create_simple_notification
from typing import Tuple, List, Dict, Any, Optional
import logging


# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def create_topbar(current_path, user_data, notifications):
    """Create ultra-modern responsive top navigation bar with glassmorphism"""
    notification_count = len(notifications)
    return html.Nav([
        html.Div([
            html.A([
                html.H4("🎓 Learning Platform", className="text-white mb-0 me-4", style={
                    'fontWeight': '700',
                    'fontSize': '1.4rem',
                    'letterSpacing': '0.5px'
                })
            ], href="/", className="navbar-brand"),
            dbc.NavbarToggler(id="navbar-toggler", n_clicks=0, style={
                'border': 'none',
                'outline': 'none',
                'boxShadow': 'none'
            }),
            dbc.Collapse([
                html.Ul([
                    html.Li(dcc.Link([
                        html.I(className="fas fa-book-open me-2"),
                        "Courses"
                    ], href="/courses", className="nav-link text-white modern-nav-link")),
                    html.Li(dcc.Link([
                        html.I(className="fas fa-user-graduate me-2"),
                        "Profile"
                    ], href="/profile", className="nav-link text-white modern-nav-link")),
                ], className="navbar-nav me-auto"),
                html.Div([
                    html.Div([
                        html.Span(f"Welcome, {user_data.get('name', 'Guest')}", className="fw-semibold text-white me-3", style={
                            'fontSize': '0.95rem',
                            'letterSpacing': '0.3px'
                        }),
                        html.I(className="fas fa-user-circle me-3", style={'fontSize': '1.8rem', 'opacity': '0.9'})
                    ], className="d-flex align-items-center me-3"),
                    dbc.DropdownMenu([
                        html.Small([
                            html.I(className="fas fa-bell me-2", style={'color': '#4f46e5'}),
                            f"{n['title']}: {n['message'][:30]}..."
                        ], className="dropdown-item notification-item") for n in notifications[:3]
                    ] if notifications else [
                        html.Small("No new notifications", className="dropdown-item text-muted fst-italic")
                    ], 
                    label=html.Span([
                        html.I(className="fas fa-bell", style={'fontSize': '1.2rem'}),
                        html.Span(f" {notification_count}", className="badge bg-danger rounded-pill notification-badge") if notification_count else ""
                    ], className="text-white notification-trigger"),
                    color="link",
                    className="ms-2 notification-dropdown")
                ], className="d-flex align-items-center")
            ], id="navbar-collapse", navbar=True, is_open=False)
        ], className="container-fluid px-4")
    ], className="navbar navbar-dark navbar-expand-lg modern-topbar", style={
        'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%)',
        'backdropFilter': 'blur(20px)',
        'padding': '1rem 0',
        'boxShadow': '0 8px 32px rgba(0, 0, 0, 0.15)',
        'position': 'sticky',
        'top': '0',
        'zIndex': '1000',
        'borderBottom': '1px solid rgba(255, 255, 255, 0.1)'
    })


def get_chapter_content_with_validation(course_id: str, chapter_id: str) -> Tuple[Optional[str], Optional[str], bool]:
    """Retrieve and validate chapter content with improved error handling"""
    db = DatabaseManager()
    
    try:
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT title, course_data FROM courses WHERE course_id = ?", (course_id,))
            row = cursor.fetchone()
            
            if not row:
                logger.error(f"Course not found: {course_id}")
                return None, f"Course '{course_id}' not found", False
            
            course_title, course_data_str = row
            try:
                course_data = json.loads(course_data_str)
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON in course_data for course_id {course_id}: {e}")
                return None, "Invalid course data format", False
            
            chapters = course_data.get('chapters', [])
            target_chapter = next((ch for ch in chapters if ch.get('id') == chapter_id), None)
            
            if not target_chapter:
                available_ids = [ch.get('id', 'N/A') for ch in chapters]
                logger.error(f"Chapter not found: {chapter_id}. Available: {available_ids}")
                return None, f"Chapter '{chapter_id}' not found. Available: {available_ids}", False
            
            content = target_chapter.get('content', '').strip()
            if not content:
                logger.warning(f"No content found for chapter_id: {chapter_id}")
                return None, "No content found in chapter", False
            
            is_structured = validate_content_structure_enhanced(content)
            logger.info(f"Retrieved content for {course_id}/{chapter_id}, length: {len(content)}, structured: {is_structured}")
            return content, None, is_structured
            
    except Exception as e:
        logger.error(f"Error retrieving content for course_id {course_id}, chapter_id {chapter_id}: {e}")
        return None, f"Error retrieving content: {str(e)}", False

def validate_content_structure_enhanced(content: str) -> bool:
    """Validate if content has structured Markdown format"""
    if not content or len(content.strip()) < 50:
        return False
    
    structure_indicators = {
        'markdown_headers': bool(re.search(r'^#+\s+.+', content, re.MULTILINE)),
        'code_blocks': bool(re.search(r'```[\s\S]*?```', content)),
        'bullet_lists': bool(re.search(r'^[-*+]\s+', content, re.MULTILINE)),
        'numbered_lists': bool(re.search(r'^\d+\.\s+', content, re.MULTILINE)),
        'examples': bool(re.search(r'example|Example|EXAMPLE|\*\*Example\*\*', content, re.IGNORECASE)),
        'syntax_patterns': bool(re.search(r'Syntax|syntax|\*\*Syntax\*\*', content, re.IGNORECASE)),
        'section_breaks': bool(re.search(r'^#{2,}\s+', content, re.MULTILINE)),
        'code_snippets': bool(re.search(r'`[^`]+`', content)),
        'bold_formatting': bool(re.search(r'\*\*[^*]+\*\*', content))
    }
    
    positive_indicators = sum(1 for indicator in structure_indicators.values() if indicator)
    is_detailed_structured = positive_indicators >= 3
    is_moderately_structured = positive_indicators >= 2 and len(content) > 300
    has_critical_structure = structure_indicators['markdown_headers'] and structure_indicators['code_blocks']
    
    result = has_critical_structure or is_detailed_structured or is_moderately_structured
    logger.info(f"Content structure validation - Indicators: {positive_indicators}/9, Result: {result}")
    logger.debug(f"Structure indicators: {structure_indicators}")
    
    return result


def parse_enhanced_content(content: str) -> List[Dict[str, Any]]:
    """Simplified parser specifically designed for your content structure"""
    if not content.strip():
        logger.warning("Empty content provided for parsing")
        return []
    
    lines = content.split('\n')
    sections = []
    current_section = None
    current_subsection = None
    current_text = []
    in_code_block = False
    code_language = ""
    code_lines = []
    
    def save_text_to_target(target):
        if current_text and target:
            text_content = '\n'.join(current_text).strip()
            if text_content:
                target['parts'].append({
                    'type': 'text', 
                    'content': text_content
                })
                logger.debug(f"Saved text to {target['title']}: {len(text_content)} chars")
        current_text.clear()
    
    def save_code_to_target(target):
        if code_lines and target:
            code_content = '\n'.join(code_lines).strip()
            if code_content:
                target['parts'].append({
                    'type': 'code',
                    'language': code_language or 'python',
                    'code': code_content
                })
                logger.debug(f"Saved code to {target['title']}: {len(code_content)} chars")
        code_lines.clear()
    
    def close_current_subsection():
        nonlocal current_subsection
        if current_subsection and current_section:
            save_text_to_target(current_subsection)
            if in_code_block:
                save_code_to_target(current_subsection)
            current_section['subsections'].append(current_subsection)
            logger.debug(f"Closed subsection: {current_subsection['title']} with {len(current_subsection['parts'])} parts")
            current_subsection = None
    
    def close_current_section():
        nonlocal current_section
        if current_section:
            close_current_subsection()
            save_text_to_target(current_section)
            if in_code_block:
                save_code_to_target(current_section)
            sections.append(current_section)
            logger.debug(f"Closed section: {current_section['title']} with {len(current_section['subsections'])} subsections")
            current_section = None
    
    for line_num, line in enumerate(lines, 1):
        stripped = line.strip()
        
        # Handle code blocks
        if stripped.startswith('```'):
            if not in_code_block:
                # Start code block
                target = current_subsection or current_section
                if target:
                    save_text_to_target(target)
                
                code_language = stripped[3:].strip() or 'python'
                in_code_block = True
                code_lines.clear()
                logger.debug(f"Started code block: {code_language}")
            else:
                # End code block
                target = current_subsection or current_section
                if target:
                    save_code_to_target(target)
                in_code_block = False
                logger.debug("Ended code block")
            continue
        
        if in_code_block:
            code_lines.append(line)
            continue
        
        # Handle main sections (# headers)
        if stripped.startswith('# '):
            close_current_section()
            
            section_title = stripped[2:].strip()
            current_section = {
                'title': section_title,
                'type': 'main',
                'parts': [],
                'subsections': [],
                'id': f'section_{len(sections)}'
            }
            logger.debug(f"Started new section: {section_title}")
            continue
        
        # Handle subsections (## headers)
        if stripped.startswith('## '):
            if not current_section:
                # Create a default section if we have orphaned subsections
                current_section = {
                    'title': 'Chapter Content',
                    'type': 'main',
                    'parts': [],
                    'subsections': [],
                    'id': 'section_default'
                }
                logger.debug("Created default section for orphaned subsection")
            
            close_current_subsection()
            
            subsection_title = stripped[3:].strip()
            current_subsection = {
                'title': subsection_title,
                'type': 'subsection',
                'parts': [],
                'id': f'subsection_{len(current_section["subsections"])}'
            }
            logger.debug(f"Started new subsection: {subsection_title}")
            continue
        
        # Handle regular content
        if stripped:
            current_text.append(line)
    
    # Close any remaining open structures
    close_current_section()
    
    # Validate results
    if not sections:
        logger.warning("No sections parsed, creating fallback")
        sections = [{
            'title': 'Chapter Content',
            'type': 'main',
            'parts': [{'type': 'text', 'content': content.strip()}],
            'subsections': [],
            'id': 'section_fallback'
        }]
    
    # Log final structure
    total_subsections = sum(len(s['subsections']) for s in sections)
    logger.info(f"PARSING COMPLETE: {len(sections)} sections, {total_subsections} subsections")
    
    for i, section in enumerate(sections):
        logger.info(f"Section {i}: '{section['title']}' - {len(section['parts'])} main parts, {len(section['subsections'])} subsections")
        for j, subsection in enumerate(section['subsections']):
            logger.info(f"  Subsection {j}: '{subsection['title']}' - {len(subsection['parts'])} parts")
            for k, part in enumerate(subsection['parts']):
                part_type = part.get('type', 'unknown')
                content_len = len(str(part.get('content', part.get('code', ''))))
                logger.debug(f"    Part {k}: {part_type} ({content_len} chars)")
    
    logger.info("Parsed sections: %s", json.dumps(sections, indent=2))
    return sections

    
def check_chapter_access(course_id: str, chapter_id: str, user_data: Dict[str, Any]) -> Dict[str, Any]:
    """Enhanced check if user has access to this chapter based on previous chapter completion"""
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    
    if not user_id:
        return {'allowed': False, 'reason': 'Invalid user session'}
    
    try:
        # Get course structure
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
            row = cursor.fetchone()
            
            if not row:
                return {'allowed': False, 'reason': 'Course not found'}
            
            course_data = json.loads(row[0])
            chapters = course_data.get('chapters', [])
            
            # Find current chapter index
            current_chapter_idx = next((i for i, ch in enumerate(chapters) if ch.get('id') == chapter_id), -1)
            
            if current_chapter_idx == -1:
                return {'allowed': False, 'reason': 'Chapter not found'}
            
            # First chapter is always unlocked
            if current_chapter_idx == 0:
                return {'allowed': True, 'reason': 'First chapter'}
            
            # Check if previous chapter was completed with score >= 70%
            previous_chapter = chapters[current_chapter_idx - 1]
            previous_chapter_id = previous_chapter.get('id')
            
            # Get user's quiz results for the previous chapter
            quiz_history = db.get_quiz_history(user_id)
            previous_quiz_results = [
                q for q in quiz_history 
                if q.get('course_id') == course_id and q.get('chapter_id') == previous_chapter_id
            ]
            
            # Check if user passed the previous chapter's quiz
            if previous_quiz_results:
                best_score = max(q.get('percentage', 0) for q in previous_quiz_results)
                if best_score >= 70:
                    return {'allowed': True, 'reason': 'Previous chapter completed with passing score'}
                else:
                    return {
                        'allowed': False, 
                        'reason': f'Complete previous chapter quiz with 70%+ score to unlock (Current best: {best_score:.0f}%)',
                        'previous_chapter': {
                            'id': previous_chapter_id,
                            'title': previous_chapter.get('title', ''),
                            'best_score': best_score,
                            'attempts': len(previous_quiz_results)
                        }
                    }
            else:
                return {
                    'allowed': False, 
                    'reason': f'Take the quiz for "{previous_chapter.get("title", "Previous Chapter")}" to unlock this chapter',
                    'previous_chapter': {
                        'id': previous_chapter_id,
                        'title': previous_chapter.get('title', ''),
                        'best_score': 0,
                        'attempts': 0
                    }
                }
                
    except Exception as e:
        logger.error(f"Error checking chapter access: {e}")
        return {'allowed': False, 'reason': 'Error validating access'}
    


def create_locked_chapter_message(access_info: Dict[str, Any], course_id: str) -> html.Div:
    """Create ultra-modern locked chapter message"""
    previous_chapter = access_info.get('previous_chapter', {})
    
    return html.Div([
        html.Div([
            html.Div([
                html.I(className="fas fa-lock fa-5x locked-icon"),
                html.H1("Chapter Locked", className="locked-title"),
                html.P(access_info.get('reason', 'Access denied'), className="locked-subtitle"),
                
                html.Div([
                    html.H4("Unlock Requirements", className="text-dark mb-4 fw-bold"),
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-arrow-left me-3 section-icon"),
                            html.Div([
                                html.H6(f'Complete "{previous_chapter.get("title", "Previous Chapter")}"', 
                                       className="mb-1 fw-semibold"),
                                html.Small(f"Current Score: {previous_chapter.get('best_score', 0)}%", 
                                         className="text-muted")
                            ])
                        ], className="d-flex align-items-center requirement-item"),
                        html.Div([
                            html.I(className="fas fa-trophy me-3 section-icon"),
                            html.Div([
                                html.H6("Achieve 70%+ Score", className="mb-1 fw-semibold"),
                                html.Small("Pass the chapter quiz", className="text-muted")
                            ])
                        ], className="d-flex align-items-center requirement-item")
                    ])
                ], className="requirement-card"),
                
                html.Div([
                    dcc.Link([
                        html.I(className="fas fa-play me-2"),
                        f'Go to "{previous_chapter.get("title", "Previous Chapter")}"'
                    ], href=f"/chapter/{course_id}_{previous_chapter.get('id')}", 
                       className="modern-btn-primary me-2 mb-2"),
                    
                    dcc.Link([
                        html.I(className="fas fa-arrow-left me-2"),
                        "Back to Courses"
                    ], href="/courses", className="modern-btn-secondary")
                ], className="mt-4")
            ], className="locked-content-card")
        ], className="locked-chapter-container")
    ])

def render_subsection(subsection: Dict[str, Any], open_by_default: bool = False) -> html.Div:
    """Render a subsection with modern styling"""
    subsection_id = subsection.get('id', 'subsection')
    subsection_title = subsection.get('title', 'Subsection')
    subsection_parts = subsection.get('parts', [])

    markdown_content = ""
    for part in subsection_parts:
        if part['type'] == 'text':
            markdown_content += part['content'].strip() + "\n\n"
        elif part['type'] == 'code':
            language = part.get('language', 'plaintext').strip()
            code_content = part.get('code', '').strip()
            markdown_content += f"```{language}\n{code_content}\n```\n\n"

    return html.Div([
        html.Div([
            dbc.Button([
                html.I(id={'type': 'chevron-icon', 'index': subsection_id}, 
                       className="fas fa-chevron-right me-3 chevron-icon-enhanced"),
                html.H5(subsection_title, className="mb-0 d-inline section-title-enhanced")
            ], 
            id={'type': 'subsection-toggle', 'index': subsection_id},
            className="w-100 text-start border-0 bg-transparent p-3")
        ], className="subsection-header-enhanced"),
        
        dbc.Collapse([
            html.Div([
                dcc.Markdown(markdown_content.strip(), className="markdown-content")
            ], className="subsection-content-enhanced")
        ], id={'type': 'subsection-collapse', 'index': subsection_id}, 
           is_open=open_by_default)
    ], className="subsection-card-enhanced fade-in")


def create_beautiful_content_display(sections: List[Dict[str, Any]]) -> List[html.Div]:
    """Create modern content display with full width"""
    if not sections:
        logger.warning("No sections to display")
        return [create_empty_content_message()]
    
    components = []
    
    for i, section in enumerate(sections):
        try:
            section_title = section.get('title', f'Section {i+1}')
            
            section_header = html.Div([
                html.H2([
                    html.Span(str(i+1), className="section-number"),
                    html.I(className="fas fa-book-open me-3 section-icon"),
                    section_title
                ], className="section-title-enhanced")
            ])
            
            section_content = []
            section_parts = section.get('parts', [])
            
            # Render main section content if any
            if section_parts:
                main_content = []
                for part in section_parts:
                    main_content.append(render_part(part))
                
                section_content.append(
                    html.Div(
                        main_content,
                        className="content-section-enhanced"
                    )
                )
            
            # Render all subsections
            subsections = section.get('subsections', [])
            if subsections:
                logger.info(f"Rendering {len(subsections)} subsections for section '{section_title}'")
                for j, subsection in enumerate(subsections):
                    subsection_component = render_subsection(subsection, open_by_default=(j==0))
                    section_content.append(subsection_component)
                    logger.debug(f"Rendered subsection {j}: {subsection.get('title')}")
            
            section_container = html.Div([
                section_header,
                html.Div(section_content, className="section-content")
            ], className="modern-chapter-card slide-up")
            
            components.append(section_container)
                
        except Exception as e:
            logger.error(f"Error processing section {i}: {e}")
            components.append(
                dbc.Alert([
                    html.I(className="fas fa-exclamation-triangle me-2"),
                    html.Strong(f"Error in section: {str(e)}")
                ], color="warning", className="mb-3")
            )
    
    if not components:
        logger.warning("No components created, showing empty message")
        return [create_empty_content_message()]
    
    return components


def render_part(part: Dict[str, Any]) -> html.Div:
    """Render a single content part"""
    if part['type'] == 'text':
        return html.Div(
            dcc.Markdown(
                part['content'].strip(),
                className="markdown-content"
            ),
            className="content-part text-part"
        )

    elif part['type'] == 'code':
        language = part.get('language', 'plaintext').strip()
        code_content = part.get('code', '').strip()
        markdown_code = f"```{language}\n{code_content}\n```"
        
        return html.Div([
            html.Div([
                html.I(className="fas fa-code me-2 section-icon"),
                html.Span(f"{language.title() if language != 'plaintext' else 'Code'}", 
                         className="code-language fw-semibold")
            ], className="code-header mb-2"),
            dcc.Markdown(
                markdown_code,
                className="markdown-content"
            )
        ], className="content-part code-part")

    else:
        return html.Div(
            f"Unknown content type: {part.get('type', 'unknown')}",
            className="content-part error-part"
        )
    

def create_empty_content_message():
    """Create empty content message"""
    return html.Div([
        html.Div([
            html.I(className="fas fa-file-alt empty-icon-enhanced"),
            html.H2("No Content Available", className="empty-title-enhanced"),
            html.P("This chapter doesn't have detailed content yet.", className="empty-subtitle-enhanced"),
            html.Ul([
                html.Li([html.I(className="fas fa-chevron-right me-2"), "Explore other chapters"]),
                html.Li([html.I(className="fas fa-chevron-right me-2"), "Check available courses"]),
                html.Li([html.I(className="fas fa-chevron-right me-2"), "Contact support for assistance"])
            ], className="list-unstyled mt-3"),
            dcc.Link("Return to Courses", href="/courses", className="modern-btn-primary mt-3")
        ])
    ], className="empty-content-enhanced")

logger = logging.getLogger(__name__)

@callback(
    [
        Output({'type': 'subsection-collapse', 'index': MATCH}, 'is_open'),
        Output({'type': 'chevron-icon', 'index': MATCH}, 'className')
    ],
    Input({'type': 'subsection-toggle', 'index': MATCH}, 'n_clicks'),
    State({'type': 'subsection-collapse', 'index': MATCH}, 'is_open'),
    prevent_initial_call=True
)

def toggle_subsection(n_clicks, is_open):
    """Toggle a single subsection's collapse state and chevron icon"""
    if not n_clicks:
        logger.debug("No clicks detected, no update")
        return dash.no_update, dash.no_update
    
    logger.debug(f"Toggling subsection with index {ctx.triggered_id['index']}, current is_open: {is_open}")
    new_is_open = not is_open
    chevron_class = f"fas fa-chevron-{'down' if new_is_open else 'right'} me-3 chevron-icon-enhanced {'chevron-rotated' if new_is_open else ''}"
    
    return new_is_open, chevron_class

def create_chapter_page(course_id, chapter_id, user_data):
    """Create enhanced chapter page with better layout"""
    if not user_data:
        return html.Div("Please log in to view chapters", className="container-fluid")
    
    # Check chapter access first
    access_info = check_chapter_access(course_id, chapter_id, user_data)
    if not access_info['allowed']:
        db = DatabaseManager()
        try:
            with sqlite3.connect(db.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT title FROM courses WHERE course_id = ?", (course_id,))
                course_result = cursor.fetchone()
                course_title = course_result[0] if course_result else "Unknown Course"
                
                notifications = db.get_notifications(user_data.get('user_id'), limit=10)
                topbar = create_topbar(
                    current_path=f'/chapter/{course_id}_{chapter_id}', 
                    user_data=user_data, 
                    notifications=notifications
                )
                
                return html.Div([
                    topbar,
                    create_locked_chapter_message(access_info, course_id)
                ])
        except Exception as e:
            logger.error(f"Error creating locked chapter page: {e}")
            return html.Div("Error loading chapter", className="alert alert-danger container")
    
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    
    try:
        chapter_content, content_error, is_structured = get_chapter_content_with_validation(course_id, chapter_id)
        
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT title, course_data FROM courses WHERE course_id = ?", (course_id,))
            course = cursor.fetchone()
            if not course:
                logger.error(f"Course not found: {course_id}")
                return html.Div("Course not found", className="alert alert-danger")
        
        course_title, course_data_str = course
        try:
            course_data = json.loads(course_data_str)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON for course_id {course_id}: {e}")
            return html.Div("Error parsing course data", className="alert alert-danger")
        
        chapter = next((ch for ch in course_data.get('chapters', []) if ch.get('id') == chapter_id), None)
        if not chapter:
            logger.error(f"Chapter not found: {chapter_id}")
            return create_chapter_not_found()
        
        progress = db.get_user_progress(user_id) or {}
        chapter_progress = progress.get(course_id, {}).get(chapter_id, {})
        notifications = db.get_notifications(user_id, limit=10)
        
        topbar = create_topbar(
            current_path=f'/chapter/{course_id}_{chapter_id}', 
            user_data=user_data, 
            notifications=notifications
        )
        
        quiz_history = db.get_quiz_history(user_id) or []
        chapter_quiz_results = [q for q in quiz_history 
                               if q.get('course_id') == course_id and q.get('chapter_id') == chapter_id]
        last_quiz_result = chapter_quiz_results[0] if chapter_quiz_results else None
        
        # FIXED LAYOUT: Use full width container
        components = [
            # Header section - full width
            html.Div([
                html.Div([
                    html.H1([
                        html.I(className="fas fa-graduation-cap me-3", style={'color': '#4b6cb7'}),
                        course_title
                    ], className="display-4 mb-2 text-dark"),
                    html.H2(chapter.get('title', 'Untitled Chapter'), className="text-muted mb-3"),
                    html.Nav([
                        html.Ol([
                            html.Li(dcc.Link("Courses", href="/courses", className="text-decoration-none text-muted"), 
                                   className="breadcrumb-item"),
                            html.Li(course_title, className="breadcrumb-item text-muted"),
                            html.Li(chapter.get('title', 'Untitled Chapter'), className="breadcrumb-item active text-dark")
                        ], className="breadcrumb bg-transparent mb-4")
                    ])
                ], className="container-fluid px-4 py-4")
            ], style={'borderBottom': '1px solid #e2e8f0'}),
            
            # Store for notifications
            dcc.Store(id='chapter-notification', data=[]),
            
            # Main content - FIXED: Full width layout
            html.Div([
                create_enhanced_chapter_content(
                    course_id, chapter_id, course_title, chapter, user_data, 
                    last_quiz_result, chapter_content, content_error, is_structured
                )
            ], className="container-fluid px-4", id='chapter-content-container')
        ]
        
        return html.Div([
            topbar, 
            html.Div(components, className="main-content", 
                    style={'paddingTop': '80px', 'background': '#f1f5f9', 'minHeight': '100vh'})
        ])
        
    except Exception as e:
        logger.error(f"Error creating chapter page: {e}")
        return html.Div([
            dbc.Alert([
                html.I(className="fas fa-exclamation-triangle me-2"),
                f"Error loading content: {str(e)}"
            ], color="danger")
        ])
    

def create_chapter_not_found():
    """Create modern not found page using CSS classes"""
    return html.Div([
        html.I(className="fas fa-search empty-icon-enhanced"),
        html.H2("Chapter Not Found", className="empty-title-enhanced"),
        html.P("The requested chapter doesn't exist or may have been moved.", 
               className="empty-subtitle-enhanced"),
        dcc.Link([
            html.I(className="fas fa-arrow-left me-2"),
            "Return to Courses"
        ], href="/courses", className="modern-btn-primary")
    ], className="empty-content-enhanced")


def create_enhanced_chapter_content(course_id, chapter_id, course_title, chapter, user_data, 
                                  quiz_result, chapter_content, content_error, is_structured):
    """Enhanced chapter content with FIXED layout and working buttons"""
    try:
        db = DatabaseManager()
        user_id = user_data.get('user_id')
        
        progress = db.get_user_progress(user_id) or {}
        chapter_progress = progress.get(course_id, {}).get(chapter_id, {})
        topics = chapter.get('topics', [])
        completed_topics = chapter_progress.get('completed_topics', [])
        completion_percentage = (len(completed_topics) / len(topics) * 100) if topics else 0
        
        # FIXED: Use row/col structure for better layout
        return html.Div([
            # Main content row with proper grid
            dbc.Row([
                # Left column - Main content (takes most space)
                dbc.Col([
                    # Progress card
                    create_progress_card(completion_percentage, completed_topics, topics),
                    
                    # Content display
                    create_content_display_section(chapter_content, content_error, is_structured),
                    
                ], width=8, className="pe-4"),
                
                # Right column - Sidebar content
                dbc.Col([
                    # Topics checklist
                    create_topics_section(topics, completed_topics, course_id, chapter_id),
                    
                    # Quiz section  
                    create_quiz_section(user_id, course_id, chapter_id, completed_topics, topics, chapter_content, db),
                    
                    # Navigation section
                    create_navigation_section(user_id, course_id, chapter_id, db),
                    
                ], width=4)
            ], className="g-4")
        ], className="py-4")
        
    except Exception as e:
        logger.error(f"Error creating enhanced chapter content: {e}")
        return html.Div([
            dbc.Alert([
                html.I(className="fas fa-exclamation-triangle me-2"),
                f"Error loading content: {str(e)}"
            ], color="danger")
        ])
    


def create_progress_card(completion_percentage, completed_topics, topics):
    """Create progress tracking card"""
    return html.Div([
        html.H4([
            html.I(className="fas fa-chart-line me-2 section-icon"),
            "Your Progress"
        ], className="mb-3 section-title-enhanced"),
        html.Div([
            dbc.Progress(
                value=completion_percentage,
                color="success" if completion_percentage >= 70 else "warning",
                className="mb-3",
                animated=True,
                striped=True,
                style={'height': '12px'}
            ),
            dbc.Row([
                dbc.Col([
                    html.H3(f"{completion_percentage:.0f}%", 
                           className="mb-0 text-success" if completion_percentage >= 70 else "mb-0 text-warning"),
                    html.Small("Complete", className="text-muted")
                ], className="text-center"),
                dbc.Col([
                    html.H3(f"{len(completed_topics)}", className="mb-0 text-info"),
                    html.Small("Topics Done", className="text-muted")
                ], className="text-center"),
                dbc.Col([
                    html.H3(f"{len(topics) - len(completed_topics)}", className="mb-0 text-secondary"),
                    html.Small("Remaining", className="text-muted")
                ], className="text-center")
            ])
        ])
    ], className="progress-card-enhanced mb-4")



def create_content_display_section(chapter_content, content_error, is_structured):
    """Create main content display section"""
    if content_error:
        return dbc.Alert([
            html.I(className="fas fa-exclamation-triangle me-2"),
            html.Strong("Content Error: "), content_error,
            html.P("Please try refreshing or contact support.", className="mb-0")
        ], color="warning", className="mb-4")
    elif chapter_content:
        if is_structured:
            sections = parse_enhanced_content(chapter_content)
            content_display = create_beautiful_content_display(sections)
        else:
            content_display = [
                html.Div([
                    dcc.Markdown(
                        chapter_content,
                        className="markdown-content"
                    )
                ], className="content-section-enhanced")
            ]
        return html.Div(content_display, className="mb-4")
    else:
        return html.Div(create_empty_content_message(), className="mb-4")


def create_topics_section(topics, completed_topics, course_id, chapter_id):
    """Create topics checklist section with FIXED buttons"""
    if not topics:
        return html.Div()
    
    topic_items = []
    for i, topic in enumerate(topics):
        is_completed = topic in completed_topics
        topic_item = html.Div([
            dbc.Row([
                dbc.Col([
                    html.I(
                        className="fas fa-check-circle text-success" if is_completed else "far fa-circle text-muted",
                        style={'fontSize': '1.2rem'}
                    ),
                ], width="auto"),
                dbc.Col([
                    html.H6(topic, className="mb-0 fw-semibold"),
                    html.Small(
                        "Completed!" if is_completed else "Mark as complete", 
                        className="text-success" if is_completed else "text-muted"
                    )
                ]),
                dbc.Col([
                    html.Button(
                        html.I(className="fas fa-check" if not is_completed else "fas fa-undo"),
                        id={'type': 'mark-topic', 'index': f"{course_id}_{chapter_id}_{i}"},
                        className="btn btn-sm " + ("btn-success" if not is_completed else "btn-outline-secondary"),
                        style={
                            'borderRadius': '50%',
                            'width': '36px',
                            'height': '36px',
                            'pointerEvents': 'auto',  # Ensures clicks are registered
                            'cursor': 'pointer',      # Visual feedback for clickability
                            'position': 'relative',   # Creates a new stacking context
                            'zIndex': 1               # Brings button above pseudo-elements/animations
                        }
                    )
                ], width="auto")
            ], className="align-items-center")
        ], className=f"topic-item-enhanced {'topic-item-completed' if is_completed else ''} p-3 mb-2")
        topic_items.append(topic_item)
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-list-check me-2 section-icon"),
            "Learning Topics"
        ], className="mb-3 section-title-enhanced"),
        html.Div(topic_items)
    ], className="modern-chapter-card mb-4")


def create_quiz_section(user_id, course_id, chapter_id, completed_topics, topics, chapter_content, db):
    """Create quiz section with proper logic"""
    all_topics_completed = len(completed_topics) == len(topics) if topics else True
    quiz_available = chapter_content and len(chapter_content.strip()) > 100 and all_topics_completed
    
    quiz_history = db.get_quiz_history(user_id) or []
    chapter_quiz_results = [q for q in quiz_history 
                           if q.get('course_id') == course_id and q.get('chapter_id') == chapter_id]
    
    best_quiz_score = 0
    quiz_attempts = len(chapter_quiz_results)
    if chapter_quiz_results:
        best_quiz_score = max(q.get('percentage', 0) for q in chapter_quiz_results)
    
    has_passed_quiz = best_quiz_score >= 70
    
    # Determine quiz button state
    if not all_topics_completed:
        quiz_button_text = "Complete Topics First"
        quiz_button_class = "modern-btn-secondary"
        quiz_button_disabled = True
        quiz_status_message = "Complete all topics to unlock quiz"
        quiz_status_icon = "fas fa-clock text-warning"
    elif not quiz_available:
        quiz_button_text = "Quiz Unavailable"
        quiz_button_class = "modern-btn-secondary"
        quiz_button_disabled = True
        quiz_status_message = "Quiz not available for this chapter"
        quiz_status_icon = "fas fa-exclamation-circle text-muted"
    elif quiz_attempts == 0:
        quiz_button_text = "Take Quiz"
        quiz_button_class = "modern-btn-primary"
        quiz_button_disabled = False
        quiz_status_message = "Quiz ready! Score 70%+ to unlock next chapter"
        quiz_status_icon = "fas fa-play-circle text-primary"
    elif has_passed_quiz:
        quiz_button_text = "Review Quiz"
        quiz_button_class = "modern-btn-success"
        quiz_button_disabled = False
        quiz_status_message = f"Passed! Best Score: {best_quiz_score:.0f}% - Next chapter unlocked"
        quiz_status_icon = "fas fa-check-circle text-success"
    else:
        quiz_button_text = "Retake Quiz"
        quiz_button_class = "modern-btn-warning"
        quiz_button_disabled = False
        quiz_status_message = f"Best Score: {best_quiz_score:.0f}% - Need 70%+ to unlock next chapter"
        quiz_status_icon = "fas fa-redo text-warning"
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-brain me-2 section-icon"),
            "Chapter Quiz"
        ], className="mb-3 section-title-enhanced"),
        
        html.P("Test your knowledge with a personalized AI-generated quiz. Score 70%+ to unlock the next chapter.", 
               className="text-muted mb-3"),
        
        # Quiz status indicator
        html.Div([
            html.I(className=f"{quiz_status_icon} me-2"),
            html.Span(quiz_status_message, className="fw-semibold small")
        ], className="quiz-status-indicator mb-3"),
        
        # Show attempt history if any
        html.Div([
            html.Small(f"Attempts: {quiz_attempts} | Best Score: {best_quiz_score:.0f}%", 
                      className="text-muted")
        ], className="mb-3") if quiz_attempts > 0 else html.Div(),
        
        # Quiz button
        dcc.Link([
            html.I(className=f"fas fa-{'brain' if 'Take' in quiz_button_text else 'redo' if 'Retake' in quiz_button_text else 'eye'} me-2"),
            quiz_button_text
        ], 
        href=f"/quiz/{course_id}_{chapter_id}" if not quiz_button_disabled else "#",
        className=f"{quiz_button_class} {'disabled' if quiz_button_disabled else ''} d-block text-center"),
        
        # Help text
        html.Small(
            "Complete all learning topics first" if not all_topics_completed else
            "Quiz generates automatically when topics are complete" if not quiz_available else
            "Great job! You've unlocked the next chapter" if has_passed_quiz else
            f"You need {70 - best_quiz_score:.0f} more points to unlock the next chapter" if quiz_attempts > 0 else
            "Take your time and review the content before starting",
            className=f"mt-2 d-block text-{'success' if has_passed_quiz else 'muted'} text-center"
        )
    ], className="quiz-section-enhanced mb-4")


def create_navigation_section(user_id, course_id, chapter_id, db):
    """Create chapter navigation section"""
    course_metadata = db.get_course_chapter_metadata(course_id)
    chapters = course_metadata.get('chapters', [])
    
    if not chapters or course_metadata.get('error'):
        return html.Div()
    
    nav_items = []
    user_quiz_history = db.get_quiz_history(user_id)
    
    for idx, ch in enumerate(chapters):
        ch_id = ch.get('id')
        ch_title = ch.get('title', f"Chapter {ch_id}")
        
        # Check if chapter is unlocked
        if idx == 0:
            is_unlocked = True
            lock_icon = "fas fa-unlock text-success"
        else:
            prev_chapter = chapters[idx - 1]
            prev_quiz_results = [
                q for q in user_quiz_history 
                if q.get('course_id') == course_id and q.get('chapter_id') == prev_chapter.get('id')
            ]
            prev_best_score = max((q.get('percentage', 0) for q in prev_quiz_results), default=0)
            is_unlocked = prev_best_score >= 70
            lock_icon = "fas fa-unlock text-success" if is_unlocked else "fas fa-lock text-warning"
        
        is_current = ch_id == chapter_id
        
        # Get current chapter's best score
        ch_quiz_results = [
            q for q in user_quiz_history 
            if q.get('course_id') == course_id and q.get('chapter_id') == ch_id
        ]
        ch_best_score = max((q.get('percentage', 0) for q in ch_quiz_results), default=0)
        
        nav_item = html.Li([
            html.I(className=f"{lock_icon} me-2"),
            dcc.Link(
                ch_title,
                href=f"/chapter/{course_id}_{ch_id}" if is_unlocked else "#",
                className=f"text-decoration-none {'text-primary fw-bold' if is_current else 'text-primary' if is_unlocked else 'text-muted'}"
            ),
            html.Small(
                " (Current)" if is_current else
                f" ({ch_best_score:.0f}%)" if ch_best_score > 0 else
                " (Locked)" if not is_unlocked else "",
                className="text-muted ms-2"
            )
        ], className=f"nav-item-enhanced {'nav-item-current' if is_current else ''} mb-2")
        nav_items.append(nav_item)
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-map me-2 section-icon"),
            "Course Progress"
        ], className="mb-3 section-title-enhanced"),
        html.Ul(nav_items, className="list-unstyled"),
        html.Hr(),
        html.Small([
            html.I(className="fas fa-info-circle me-2"),
            "Score 70%+ on each chapter's quiz to unlock the next one."
        ], className="text-muted fst-italic")
    ], className="chapter-nav-enhanced mb-4")


@callback(
    [Output('chapter-notification', 'children', allow_duplicate=True),
     Output('notification-store', 'data', allow_duplicate=True),
     Output('chapter-content-container', 'children', allow_duplicate=True)],
    Input({'type': 'mark-topic', 'index': ALL}, 'n_clicks'),
    [State('user-session', 'data'),
     State('notification-store', 'data'),
     State('url', 'pathname')],
    prevent_initial_call=True
)

def handle_enhanced_topic_completion(n_clicks_list, user_data, notifications, pathname):
    """FIXED: Enhanced topic completion handler"""
    if not ctx.triggered or not any(n_clicks_list) or not user_data:
        return dash.no_update, dash.no_update, dash.no_update
    
    db = DatabaseManager()
    user_id = user_data.get('user_id')
    
    if not user_id:
        error_notification = create_simple_notification("Error", "Invalid user session", "error")
        return error_notification, notifications or [], dash.no_update
    
    triggered_id = ctx.triggered_id
    if not triggered_id:
        return dash.no_update, dash.no_update, dash.no_update
    
    try:
        # Parse the triggered button ID
        parts = triggered_id['index'].split('_')
        topic_idx = int(parts[-1])
        chapter_id = parts[-2]
        course_id = '_'.join(parts[:-2])
        
        # Get course and chapter data
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
            result = cursor.fetchone()
            if not result:
                error_notification = create_simple_notification("Error", "Course not found", "error")
                return error_notification, notifications or [], dash.no_update
            
            course_data = json.loads(result[0])
            chapter = next((ch for ch in course_data.get('chapters', []) if ch.get('id') == chapter_id), None)
            if not chapter:
                error_notification = create_simple_notification("Error", "Chapter not found", "error")
                return error_notification, notifications or [], dash.no_update
        
        topics = chapter.get('topics', [])
        if topic_idx >= len(topics):
            error_notification = create_simple_notification("Error", "Invalid topic", "error")
            return error_notification, notifications or [], dash.no_update
        
        topic = topics[topic_idx]
        
        # Update progress
        progress = db.get_user_progress(user_id) or {}
        chapter_progress = progress.get(course_id, {}).get(chapter_id, {})
        completed_topics = chapter_progress.get('completed_topics', [])
        
        if topic in completed_topics:
            completed_topics.remove(topic)
            message = f"Topic '{topic}' marked as incomplete"
            alert_type = "warning"
        else:
            completed_topics.append(topic)
            message = f"Topic '{topic}' completed!"
            alert_type = "success"
        
        is_chapter_completed = len(completed_topics) == len(topics)
        chapter_progress['completed_topics'] = completed_topics
        
        progress[course_id] = progress.get(course_id, {})
        progress[course_id][chapter_id] = chapter_progress
        
        # Save to database
        db.update_progress(
            user_id=user_id,
            course_id=course_id,
            chapter_id=chapter_id,
            score=chapter_progress.get('score', 0),
            is_completed=is_chapter_completed,
            progress_data=chapter_progress
        )
        
        # Auto-generate quiz when all topics completed
        if is_chapter_completed and not chapter_progress.get('quiz_generated'):
            try:
                chapter_content, content_error, is_structured = get_chapter_content_with_validation(course_id, chapter_id)
                
                if not content_error and chapter_content:
                    sections = parse_enhanced_content(chapter_content)
                    if sections:
                        user_profile = db.get_user_profile(user_id) or {}
                        topics_list = chapter.get('topics', ['General'])
                        difficulty = chapter.get('difficulty', 'intermediate')
                        quiz_data = generate_quiz(
                            profile=user_profile,
                            course_id=course_id,
                            chapter_id=chapter_id,
                            structured_content=sections,
                            topics=topics_list,
                            difficulty=difficulty,
                            num_questions=5
                        )
                        
                        if 'error' not in quiz_data:
                            db.store_quiz(user_id, course_id, chapter_id, quiz_data)
                            chapter_progress['quiz_generated'] = True
                            db.update_progress(
                                user_id=user_id,
                                course_id=course_id,
                                chapter_id=chapter_id,
                                score=chapter_progress.get('score', 0),
                                is_completed=True,
                                progress_data=chapter_progress
                            )
                            message += " Quiz generated!"
            except Exception as quiz_error:
                logger.error(f"Error in auto-quiz generation: {quiz_error}")
        
        # Create notification
        alert = create_simple_notification("Progress Updated", message, alert_type)
        
        # Update notifications
        notifications = notifications or []
        notifications.append({
            'title': 'Learning Progress',
            'message': message,
            'type': alert_type,
            'timestamp': datetime.now().isoformat()
        })
        
        db.add_notification(user_id, 'Learning Progress', message, alert_type)
        
        # Refresh content
        try:
            quiz_history = db.get_quiz_history(user_id) or []
            chapter_quiz_results = [q for q in quiz_history 
                                   if q.get('course_id') == course_id and q.get('chapter_id') == chapter_id]
            last_quiz_result = chapter_quiz_results[0] if chapter_quiz_results else None
            
            updated_chapter_content, updated_error, updated_structured = get_chapter_content_with_validation(course_id, chapter_id)
            
            updated_content = create_enhanced_chapter_content(
                course_id, chapter_id, course_data.get('title', 'Unknown Course'), 
                chapter, user_data, last_quiz_result, updated_chapter_content, 
                updated_error, updated_structured
            )
            
            return alert, notifications, updated_content
        except Exception as content_error:
            logger.error(f"Error updating content: {content_error}")
            return alert, notifications, dash.no_update
        
    except Exception as e:
        logger.error(f"Error handling topic completion: {e}")
        error_notification = create_simple_notification("Error", f"Failed to update progress: {str(e)}", "error")
        return error_notification, notifications or [], dash.no_update
    


def refresh_chapter_content(n_clicks, user_data, pathname):
    """Refresh chapter content on demand"""
    if not n_clicks or not user_data or not pathname:
        return dash.no_update, None
    
    try:
        path_parts = pathname.strip('/').split('/')
        if len(path_parts) < 2 or path_parts[0] != 'chapter':
            logger.error(f"Invalid pathname: {pathname}")
            return dash.no_update, None
        
        course_chapter = path_parts[1]
        if '_' not in course_chapter:
            logger.error(f"Invalid course_chapter format: {course_chapter}")
            return dash.no_update, None
        
        course_id, chapter_id = course_chapter.rsplit('_', 1)
        
        db = DatabaseManager()
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT title, course_data FROM courses WHERE course_id = ?", (course_id,))
            result = cursor.fetchone()
            if not result:
                logger.error(f"Course not found for course_id: {course_id}")
                return dash.no_update, create_toast_notification("Error", "Course not found", "error")
            
            course_title, course_data_str = result
            try:
                course_data = json.loads(course_data_str)
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON for course_id {course_id}: {e}")
                return dash.no_update, create_toast_notification("Error", "Invalid course data", "error")
            
            chapter = next((ch for ch in course_data.get('chapters', []) if ch.get('id') == chapter_id), None)
            if not chapter:
                logger.error(f"Chapter not found for chapter_id: {chapter_id}")
                return dash.no_update, create_toast_notification("Error", "Chapter not found", "error")
        
        chapter_content, content_error, is_structured = get_chapter_content_with_validation(course_id, chapter_id)
        quiz_history = db.get_quiz_history(user_data.get('user_id')) or []
        chapter_quiz_results = [q for q in quiz_history 
                               if q.get('course_id') == course_id and q.get('chapter_id') == chapter_id]
        last_quiz_result = chapter_quiz_results[0] if chapter_quiz_results else None
        
        refreshed_content = create_enhanced_chapter_content(
            course_id, chapter_id, course_title, chapter, user_data,
            last_quiz_result, chapter_content, content_error, is_structured
        )
        
        return refreshed_content, create_toast_notification("Content Refreshed", "Chapter content updated", "info")
        
    except Exception as e:
        logger.error(f"Error refreshing chapter content: {e}")
        return dash.no_update, create_toast_notification("Refresh Failed", f"Error: {str(e)}", "error")