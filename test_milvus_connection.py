from pymilvus import connections, utility, Collection

def connect_milvus(host="localhost", port="19530"):
    """Connect to Milvus server."""
    connections.connect("default", host=host, port=port)
    print(f"✅ Connected to Milvus at {host}:{port}")


def list_collections():
    """List all available collections."""
    collections = utility.list_collections()
    if not collections:
        print("⚠️ No collections found.")
    else:
        print("📚 Available collections:")
        for c in collections:
            print(f" - {c}")
    return collections


def count_entries(collection_name):
    """Return total number of entries (vectors) in a collection."""
    if not utility.has_collection(collection_name):
        print(f"❌ Collection '{collection_name}' does not exist.")
        return 0

    collection = Collection(collection_name)
    collection.load()
    total = collection.num_entities
    print(f"📊 Total entries in '{collection_name}': {total}")
    return total


def show_entries(collection_name, limit=5):
    """Show sample entries from a collection."""
    if not utility.has_collection(collection_name):
        print(f"❌ Collection '{collection_name}' does not exist.")
        return

    collection = Collection(collection_name)
    collection.load()

    print(f"📖 Fields in '{collection_name}':")
    for field in collection.schema.fields:
        print(f" - {field.name} ({field.dtype})")

    # Milvus 2.x does not have 'field_names' directly
    field_names = [f.name for f in collection.schema.fields]

    try:
        results = collection.query(
            expr="",
            output_fields=field_names,
            limit=limit
        )
        print(f"\n✅ Showing {len(results)} entries from '{collection_name}':")
        for i, r in enumerate(results, start=1):
            print(f"{i}. {r}")

    except Exception as e:
        print(f"⚠️ Error fetching entries: {e}")


def drop_collection(collection_name):
    """Drop a single collection."""
    if utility.has_collection(collection_name):
        utility.drop_collection(collection_name)
        print(f"🗑️ Dropped collection: {collection_name}")
    else:
        print(f"⚠️ Collection '{collection_name}' not found.")


def drop_all_collections(confirm=False):
    """Drop all collections (use confirm=True to skip prompt)."""
    collections = utility.list_collections()
    if not collections:
        print("⚠️ No collections to drop.")
        return

    if not confirm:
        user_input = input(f"⚠️ This will delete ALL {len(collections)} collections. Type 'yes' to continue: ")
        if user_input.strip().lower() != "yes":
            print("❎ Cancelled.")
            return

    for c in collections:
        utility.drop_collection(c)
        print(f"🗑️ Dropped: {c}")

    print("✅ All collections dropped.")



# 1️⃣ Connect to Milvus
connect_milvus(host="localhost", port="19530")

# 2️⃣ List all collections
collections = list_collections()

# 3️⃣ If any collections exist, show entries from one
for c in collections:
    if collections:
        t = count_entries(c)
        print(f"\n--- Checking entries for collection: {c}  total: {t}---")
        show_entries(c, limit=3)
    else:
        print("No collections to inspect.")

# 4️⃣ Drop a specific collection (⚠️ irreversible)
# drop_collection("viacom18_movies_hindi_audio")

# 5️⃣ Drop ALL collections (⚠️ dangerous)
# drop_all_collections(confirm=True)
