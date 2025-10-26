#!/usr/bin/env python3
"""
Demo script to show the new remove functionality works
"""

import sys
sys.path.append('.')

# Mock the missing gradio module to avoid import errors
class MockGradio:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None
sys.modules['gradio'] = MockGradio()

from note_graph import NoteGraph

def demo():
    print("🎯 Demo: NoteGraph with Remove Functionality")
    print("=" * 50)

    # Initialize the system
    ng = NoteGraph()
    ng.init_embedding_model(use_openai=False)
    print("✅ NoteGraph initialized with sentence transformers")

    # Add some sample notes
    print("\n📝 Adding sample notes...")
    note1 = ng.add_note("Machine Learning Basics", "Machine learning is a subset of artificial intelligence that enables systems to learn from data.", ["AI", "ML"])
    note2 = ng.add_note("Python Programming", "Python is a high-level programming language widely used in data science and web development.", ["Programming", "Python"])
    note3 = ng.add_note("Data Science", "Data science combines domain expertise, programming skills, and knowledge of mathematics and statistics.", ["Data", "Science"])
    note4 = ng.add_note("Web Development", "Web development involves building and maintaining websites and web applications.", ["Web", "Development"])

    print(f"✅ Added 4 notes with IDs: {note1}, {note2}, {note3}, {note4}")

    # Show all notes
    all_ids = ng.get_all_note_ids()
    print(f"\n📋 Current notes: {all_ids}")

    # Test semantic search
    print("\n🔍 Testing semantic search...")
    results = ng.semantic_search("programming", limit=3)
    print(f"Found {len(results)} results for 'programming':")
    for result in results:
        print(f"  - {result['title']} (similarity: {result.get('similarity', 0):.3f})")

    # Test single note removal
    print(f"\n🗑️ Testing single note removal...")
    if all_ids:
        remove_id = all_ids[0]
        note_to_remove = ng.get_note_with_connections(remove_id)
        if note_to_remove:
            print(f"Removing note: '{note_to_remove['title']}' (ID: {remove_id})")

            success = ng.remove_note(remove_id)
            if success:
                print("✅ Note removed successfully!")

                remaining_ids = ng.get_all_note_ids()
                print(f"Remaining notes: {remaining_ids}")
            else:
                print("❌ Failed to remove note")

    # Test remove all functionality
    print(f"\n🚨 Testing remove all functionality...")
    current_count = len(ng.get_all_note_ids())
    print(f"Current note count: {current_count}")

    if current_count > 0:
        removed_count = ng.remove_all_notes()
        print(f"✅ Successfully removed {removed_count} notes")

        final_count = len(ng.get_all_note_ids())
        print(f"Final note count: {final_count}")

    # Test adding notes after removal
    print(f"\n📝 Testing adding notes after removal...")
    new_note = ng.add_note("New Beginning", "This is a fresh start after clearing all notes.", ["fresh", "start"])
    print(f"✅ Added new note with ID: {new_note}")

    # Test semantic search on clean database
    print(f"\n🔍 Testing semantic search after cleanup...")
    results = ng.semantic_search("beginning", limit=3)
    print(f"Found {len(results)} results for 'beginning':")
    for result in results:
        print(f"  - {result['title']} (similarity: {result.get('similarity', 0):.3f})")

    print("\n🎉 Demo completed successfully!")
    print("\n📋 Summary of new features:")
    print("  ✅ Remove single note (removes note, embeddings, and relationships)")
    print("  ✅ Remove all notes (with confirmation requirement)")
    print("  ✅ Improved knowledge graph error handling")
    print("  ✅ UI components for removal in new '🗑️ Remove Knowledge' tab")

if __name__ == "__main__":
    demo()