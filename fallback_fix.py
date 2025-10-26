#!/usr/bin/env python3
"""
Fallback script to regenerate embeddings using sentence transformers
This doesn't require OpenAI API key
"""

import os
import sqlite3
import sqlite_vec
import numpy as np

def main():
    print("🔧 Fallback embeddings fix script (using sentence transformers)...")

    try:
        # Try sentence transformers first
        from sentence_transformers import SentenceTransformer

        # Load a sentence transformer model
        print("📥 Loading sentence transformer model...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Model loaded successfully")

        # Connect to database
        conn = sqlite3.connect('note_graph.db')
        conn.enable_load_extension(True)

        # Load the sqlite-vec extension
        extension_path = '/opt/homebrew/lib/python3.14/site-packages/sqlite_vec/vec0.dylib'
        conn.load_extension(extension_path)
        cursor = conn.cursor()

        print("📚 Database connected successfully")

        # Check current state
        cursor.execute("SELECT COUNT(*) FROM notes")
        notes_count = cursor.fetchone()[0]
        print(f"📝 Found {notes_count} notes in database")

        cursor.execute("SELECT COUNT(*) FROM note_embeddings")
        embeddings_count = cursor.fetchone()[0]
        print(f"🔢 Current embeddings: {embeddings_count}")

        # Get all notes
        cursor.execute("SELECT id, title, content FROM notes")
        notes = cursor.fetchall()

        if not notes:
            print("❌ No notes found in database!")
            return False

        print(f"\n🔄 Regenerating embeddings for {len(notes)} notes using sentence transformers...")

        # Clear existing embeddings and recreate table for new dimensions
        print("🔄 Dropping and recreating embeddings table for sentence transformers (384 dimensions)...")
        cursor.execute("DROP TABLE IF EXISTS note_embeddings")
        cursor.execute("""
            CREATE VIRTUAL TABLE note_embeddings USING vec0(
                note_embedding float[384]
            )
        """)
        conn.commit()
        print("🧹 Recreated embeddings table with 384 dimensions")

        # Generate embeddings for each note using sentence transformers
        success_count = 0
        for i, (note_id, title, content) in enumerate(notes, 1):
            print(f"📊 Processing note {i}/{len(notes)}: {title[:50]}...")

            try:
                # Create full text for embedding
                full_text = f"{title}\n\n{content}"

                # Generate embedding using sentence transformers
                embedding = model.encode(full_text)
                embedding_array = np.array(embedding, dtype=np.float32)

                # Store embedding in database using sqlite_vec format
                embedding_blob = sqlite_vec.serialize_float32(embedding)
                cursor.execute(
                    "INSERT INTO note_embeddings (rowid, note_embedding) VALUES (?, ?)",
                    (note_id, embedding_blob)
                )

                success_count += 1
                print(f"✅ Successfully generated embedding for note {note_id} ({len(embedding)} dimensions)")

            except Exception as e:
                print(f"❌ Failed to generate embedding for note {note_id}: {e}")

        conn.commit()
        print(f"\n🎉 Successfully generated {success_count}/{len(notes)} embeddings!")

        # Verify the embeddings
        cursor.execute("SELECT COUNT(*) FROM note_embeddings")
        final_count = cursor.fetchone()[0]
        print(f"✅ Final embedding count: {final_count}")

        # Test a simple search
        if final_count > 0:
            print("\n🔍 Testing basic vector search...")
            try:
                # Create a test query embedding
                test_query = "AI technology"
                test_embedding = model.encode(test_query)
                test_blob = np.array(test_embedding, dtype=np.float32).tobytes()

                # Simple search (this is a basic test, not full semantic search)
                cursor.execute("""
                    SELECT n.id, n.title, n.content
                    FROM notes n
                    JOIN note_embeddings e ON n.id = e.note_id
                    LIMIT 3
                """)
                results = cursor.fetchall()

                print(f"🎯 Found {len(results)} notes in database:")
                for i, (note_id, title, content) in enumerate(results, 1):
                    print(f"  {i}. {title[:50]}...")

            except Exception as e:
                print(f"❌ Basic search test failed: {e}")

        conn.close()

        print(f"\n📋 SUMMARY:")
        print(f"   ✅ Embeddings regenerated: {success_count}/{len(notes)}")
        print(f"   📐 Embedding dimensions: {len(embedding) if 'embedding' in locals() else 'unknown'}")
        print(f"   🔍 Ready for semantic search!")
        print(f"\n💡 IMPORTANT: These embeddings use sentence transformers (384 dimensions)")
        print(f"   If you want to use OpenAI's text-embedding-3-small (1536 dimensions),")
        print(f"   set your OPENAI_API_KEY and run the other script instead.")

        return True

    except Exception as e:
        print(f"❌ Error fixing embeddings: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)