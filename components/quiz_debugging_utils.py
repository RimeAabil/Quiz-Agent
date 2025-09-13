# quiz_debugging_utils.py - Debugging utilities for quiz content issues
"""
Debugging utilities to help diagnose and fix quiz content display issues
"""

import json
import sqlite3
from database.database import DatabaseManager
from components.chapter import get_chapter_content_with_validation, parse_enhanced_content
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

def diagnose_quiz_content_issue(course_id: str, chapter_id: str, user_id: str = None):
    """
    Comprehensive diagnosis of quiz content issues
    Returns detailed report of what's happening with content retrieval
    """
    diagnosis = {
        'timestamp': datetime.now().isoformat(),
        'course_id': course_id,
        'chapter_id': chapter_id,
        'user_id': user_id,
        'steps': [],
        'issues': [],
        'recommendations': []
    }
    
    try:
        db = DatabaseManager()
        
        # Step 1: Check if course exists
        diagnosis['steps'].append("1. Checking course existence...")
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT title, course_data FROM courses WHERE course_id = ?", (course_id,))
            course_row = cursor.fetchone()
            
            if not course_row:
                diagnosis['issues'].append(f"❌ Course '{course_id}' not found in database")
                diagnosis['recommendations'].append("Verify the course_id exists in your courses table")
                return diagnosis
            
            course_title, course_data_str = course_row
            diagnosis['steps'].append(f"✅ Course found: '{course_title}'")
        
        # Step 2: Parse course JSON data
        diagnosis['steps'].append("2. Parsing course JSON data...")
        try:
            course_data = json.loads(course_data_str)
            diagnosis['steps'].append("✅ JSON data parsed successfully")
            diagnosis['course_data_keys'] = list(course_data.keys())
        except json.JSONDecodeError as e:
            diagnosis['issues'].append(f"❌ JSON parsing failed: {str(e)}")
            diagnosis['recommendations'].append("Fix the JSON format in your course_data column")
            return diagnosis
        
        # Step 3: Check chapters structure
        diagnosis['steps'].append("3. Checking chapters structure...")
        chapters = course_data.get('chapters', [])
        if not chapters:
            diagnosis['issues'].append("❌ No chapters found in course data")
            diagnosis['recommendations'].append("Add chapters array to your course JSON data")
            return diagnosis
        
        diagnosis['steps'].append(f"✅ Found {len(chapters)} chapters")
        diagnosis['available_chapter_ids'] = [ch.get('id') for ch in chapters if isinstance(ch, dict)]
        
        # Step 4: Find target chapter
        diagnosis['steps'].append(f"4. Looking for chapter '{chapter_id}'...")
        target_chapter = next((ch for ch in chapters if ch.get('id') == chapter_id), None)
        
        if not target_chapter:
            diagnosis['issues'].append(f"❌ Chapter '{chapter_id}' not found")
            diagnosis['recommendations'].append(f"Use one of these chapter IDs: {diagnosis['available_chapter_ids']}")
            return diagnosis
        
        diagnosis['steps'].append(f"✅ Chapter found: '{target_chapter.get('title', 'No title')}'")
        diagnosis['chapter_keys'] = list(target_chapter.keys())
        
        # Step 5: Check content sources
        diagnosis['steps'].append("5. Checking content sources...")
        content_sources = ['detailed_content', 'content', 'description']
        content_analysis = {}
        
        for source in content_sources:
            content = target_chapter.get(source, '')
            content_analysis[source] = {
                'exists': bool(content),
                'length': len(content) if content else 0,
                'preview': content[:100] if content else 'Empty'
            }
        
        diagnosis['content_analysis'] = content_analysis
        
        # Find best content source
        best_content = None
        best_source = None
        for source in content_sources:
            content = target_chapter.get(source, '').strip()
            if content and len(content) > 50:  # Minimum viable length
                best_content = content
                best_source = source
                break
        
        if best_content:
            diagnosis['steps'].append(f"✅ Best content source: '{best_source}' ({len(best_content)} chars)")
            diagnosis['content_ready'] = True
        else:
            diagnosis['issues'].append("❌ No usable content found in any source")
            diagnosis['recommendations'].append("Add substantial content to detailed_content, content, or description fields")
            diagnosis['content_ready'] = False
        
        # Step 6: Test content retrieval function
        diagnosis['steps'].append("6. Testing content retrieval function...")
        try:
            retrieved_content, error, is_structured = get_chapter_content_with_validation(course_id, chapter_id)
            
            if error:
                diagnosis['issues'].append(f"❌ Content retrieval failed: {error}")
                diagnosis['recommendations'].append("Check the get_chapter_content_with_validation function implementation")
            else:
                diagnosis['steps'].append(f"✅ Content retrieved successfully ({len(retrieved_content)} chars, structured: {is_structured})")
                diagnosis['retrieved_content_preview'] = retrieved_content[:200] if retrieved_content else 'Empty'
                
                # Test content parsing
                if is_structured:
                    sections = parse_enhanced_content(retrieved_content)
                    diagnosis['parsed_sections'] = len(sections)
                    diagnosis['section_titles'] = [s.get('title') for s in sections]
                
        except Exception as e:
            diagnosis['issues'].append(f"❌ Content retrieval function error: {str(e)}")
            diagnosis['recommendations'].append("Check imports and function implementation in chapter.py")
        
        # Step 7: Check user prerequisites (if user_id provided)
        if user_id:
            diagnosis['steps'].append("7. Checking user prerequisites...")
            try:
                progress = db.get_user_progress(user_id) or {}
                chapter_progress = progress.get(course_id, {}).get(chapter_id, {})
                
                diagnosis['user_progress'] = {
                    'has_progress': bool(chapter_progress),
                    'is_unlocked': chapter_progress.get('is_unlocked', False),
                    'completed_topics': chapter_progress.get('completed_topics', []),
                    'quiz_completed': chapter_progress.get('quiz_completed', False)
                }
                
                # Check topics completion
                topics = target_chapter.get('topics', [])
                completed_topics = chapter_progress.get('completed_topics', [])
                missing_topics = [t for t in topics if t not in completed_topics]
                
                if missing_topics:
                    diagnosis['issues'].append(f"❌ Incomplete topics: {missing_topics}")
                    diagnosis['recommendations'].append("Complete all chapter topics before taking quiz")
                else:
                    diagnosis['steps'].append("✅ All topics completed")
                
            except Exception as e:
                diagnosis['issues'].append(f"❌ Error checking user progress: {str(e)}")
        
        # Final assessment
        if not diagnosis['issues']:
            diagnosis['overall_status'] = "✅ READY - Quiz should work properly"
        else:
            diagnosis['overall_status'] = f"❌ ISSUES FOUND - {len(diagnosis['issues'])} problems detected"
        
        return diagnosis
        
    except Exception as e:
        diagnosis['issues'].append(f"❌ System error during diagnosis: {str(e)}")
        diagnosis['overall_status'] = "❌ SYSTEM ERROR"
        return diagnosis

def test_content_retrieval_chain():
    """
    Test the entire content retrieval chain with sample data
    """
    print("Testing Content Retrieval Chain")
    print("=" * 50)
    
    # Test cases
    test_cases = [
        ("python_programming", "1"),
        ("web_development", "intro"),
        ("data_science_basics", "1"),
        ("invalid_course", "1"),
        ("python_programming", "999")
    ]
    
    for course_id, chapter_id in test_cases:
        print(f"\nTesting: {course_id} / {chapter_id}")
        print("-" * 30)
        
        diagnosis = diagnose_quiz_content_issue(course_id, chapter_id)
        
        print(f"Status: {diagnosis['overall_status']}")
        if diagnosis['issues']:
            print("Issues found:")
            for issue in diagnosis['issues']:
                print(f"  {issue}")
        
        if diagnosis.get('content_ready'):
            print("✅ Content is ready for quiz generation")
        else:
            print("❌ Content not ready for quiz generation")

def validate_database_structure():
    """
    Validate that the database has the expected structure for content retrieval
    """
    print("Validating Database Structure")
    print("=" * 40)
    
    try:
        db = DatabaseManager()
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            
            # Check if courses table exists
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='courses'")
            if not cursor.fetchone():
                print("❌ 'courses' table not found")
                return False
            
            print("✅ 'courses' table exists")
            
            # Check table structure
            cursor.execute("PRAGMA table_info(courses)")
            columns = cursor.fetchall()
            column_names = [col[1] for col in columns]
            
            required_columns = ['course_id', 'title', 'course_data']
            missing_columns = [col for col in required_columns if col not in column_names]
            
            if missing_columns:
                print(f"❌ Missing columns: {missing_columns}")
                return False
            
            print("✅ Required columns present")
            
            # Check for sample data
            cursor.execute("SELECT COUNT(*) FROM courses")
            course_count = cursor.fetchone()[0]
            print(f"📊 Found {course_count} courses in database")
            
            if course_count == 0:
                print("⚠️  No courses found - add some test data")
                return False
            
            # Sample first course
            cursor.execute("SELECT course_id, title, course_data FROM courses LIMIT 1")
            sample = cursor.fetchone()
            
            if sample:
                course_id, title, data = sample
                print(f"📋 Sample course: {course_id} - {title}")
                
                try:
                    parsed_data = json.loads(data)
                    chapters = parsed_data.get('chapters', [])
                    print(f"📖 Sample has {len(chapters)} chapters")
                    
                    if chapters:
                        first_chapter = chapters[0]
                        content_sources = ['detailed_content', 'content', 'description']
                        for source in content_sources:
                            content = first_chapter.get(source, '')
                            if content:
                                print(f"✅ {source}: {len(content)} characters")
                            else:
                                print(f"❌ {source}: empty")
                    
                except json.JSONDecodeError:
                    print("❌ Sample course data is not valid JSON")
                    return False
            
            return True
            
    except Exception as e:
        print(f"❌ Database validation error: {str(e)}")
        return False

def fix_missing_content(course_id: str, chapter_id: str, sample_content: str = None):
    """
    Helper function to add content to a chapter that's missing it
    """
    if not sample_content:
        sample_content = f"""
# Chapter {chapter_id}

This chapter covers important concepts related to the course material.

## Key Topics

- Fundamental concepts
- Practical applications
- Best practices

## Examples

```python
# Example code
print("Hello, World!")
```

## Summary

This chapter provides a foundation for understanding the subject matter.
"""
    
    try:
        db = DatabaseManager()
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            
            # Get current course data
            cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
            result = cursor.fetchone()
            
            if not result:
                print(f"❌ Course {course_id} not found")
                return False
            
            course_data = json.loads(result[0])
            chapters = course_data.get('chapters', [])
            
            # Find and update target chapter
            for chapter in chapters:
                if chapter.get('id') == chapter_id:
                    if not chapter.get('detailed_content'):
                        chapter['detailed_content'] = sample_content.strip()
                        print(f"✅ Added detailed_content to chapter {chapter_id}")
                    
                    if not chapter.get('content'):
                        chapter['content'] = sample_content[:200] + "..."
                        print(f"✅ Added basic content to chapter {chapter_id}")
                    
                    # Update database
                    cursor.execute(
                        "UPDATE courses SET course_data = ? WHERE course_id = ?",
                        (json.dumps(course_data), course_id)
                    )
                    conn.commit()
                    print(f"✅ Database updated for course {course_id}")
                    return True
            
            print(f"❌ Chapter {chapter_id} not found in course {course_id}")
            return False
            
    except Exception as e:
        print(f"❌ Error fixing content: {str(e)}")
        return False

# Quick test functions you can run
def quick_test_quiz_content(course_id="python_programming", chapter_id="1"):
    """Quick test of the entire quiz content pipeline"""
    print(f"QUICK TEST: {course_id} / {chapter_id}")
    print("=" * 50)
    
    # Test 1: Basic content retrieval
    print("1. Testing content retrieval...")
    try:
        content, error, structured = get_chapter_content_with_validation(course_id, chapter_id)
        if error:
            print(f"   ❌ Error: {error}")
            return False
        else:
            print(f"   ✅ Retrieved {len(content)} characters, structured: {structured}")
    except Exception as e:
        print(f"   ❌ Exception: {str(e)}")
        return False
    
    # Test 2: Content parsing
    print("2. Testing content parsing...")
    try:
        if structured:
            sections = parse_enhanced_content(content)
            print(f"   ✅ Parsed into {len(sections)} sections")
            for i, section in enumerate(sections[:3]):  # Show first 3
                print(f"      Section {i+1}: {section.get('title', 'No title')}")
        else:
            print("   ⚠️  Content not structured, will use as plain text")
    except Exception as e:
        print(f"   ❌ Parsing error: {str(e)}")
        return False
    
    # Test 3: Content suitability for quiz
    print("3. Testing quiz suitability...")
    word_count = len(content.split())
    has_examples = 'example' in content.lower() or '```' in content
    
    if word_count >= 100 and has_examples:
        print(f"   ✅ Content suitable for quiz ({word_count} words, has examples)")
    elif word_count >= 50:
        print(f"   ⚠️  Content marginal for quiz ({word_count} words)")
    else:
        print(f"   ❌ Content too short for quiz ({word_count} words)")
        return False
    
    print("\n🎉 All tests passed - quiz should work!")
    return True

if __name__ == "__main__":
    # Run diagnostics when this file is executed directly
    print("Running Quiz Content Diagnostics")
    print("=" * 60)
    
    # Validate database structure first
    if validate_database_structure():
        print("\n" + "=" * 60)
        
        # Test content retrieval chain
        test_content_retrieval_chain()
        
        print("\n" + "=" * 60)
        
        # Quick test with default values
        quick_test_quiz_content()
    else:
        print("\n❌ Database structure validation failed")
        print("Please fix database issues before testing content retrieval")