package knowledge

import (
	"context"
	"database/sql"
	"errors"
	"math"
	"path/filepath"
	"testing"
)

func TestSearchWithEmbedderFallsBackToLexicalOnEmbedError(t *testing.T) {
	kdb := openRetrievalTestDB(t)
	if _, err := kdb.IngestText("NPU Contention Note", "The production runbook documents NPU fallback behavior.", "scooter", "runbook.md"); err != nil {
		t.Fatalf("IngestText() error = %v", err)
	}

	failingEmbedder := fixedEmbedder{
		model:   "bge-m3-rknn2-rk3588",
		version: "v1",
		err:     errors.New("rknn context busy while LLM is active"),
	}

	results, err := kdb.SearchWithEmbedder(context.Background(), "production", "scooter", 5, failingEmbedder)
	if err != nil {
		t.Fatalf("SearchWithEmbedder() error = %v; want lexical fallback", err)
	}
	if len(results) == 0 {
		t.Fatal("expected lexical fallback results, got 0")
	}
	if results[0].Title != "NPU Contention Note" {
		t.Errorf("top result title = %q, want %q", results[0].Title, "NPU Contention Note")
	}
}

func TestDocumentReplacementCleansUpChunkEmbeddings(t *testing.T) {
	kdb := openRetrievalTestDB(t)
	embedder := fixedEmbedder{
		model:   "bge-m3-rknn2-rk3588",
		version: "v1",
		vectors: map[string][]float32{
			"first version text":  {1, 0, 0},
			"second version text": {0, 1, 0},
		},
	}

	docPath := filepath.Join(t.TempDir(), "doc.md")
	firstDocID, err := kdb.IngestTextWithEmbedder(context.Background(), "Doc", "first version text", "scooter", docPath, embedder)
	if err != nil {
		t.Fatalf("first IngestTextWithEmbedder() error = %v", err)
	}

	var firstEmbeddingCount int
	if err := kdb.db.QueryRow(`
		SELECT COUNT(*) FROM chunk_embeddings
		WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)
	`, firstDocID).Scan(&firstEmbeddingCount); err != nil {
		t.Fatalf("query first embeddings count: %v", err)
	}
	if firstEmbeddingCount == 0 {
		t.Fatal("expected stored embeddings for first document version")
	}

	secondDocID, err := kdb.IngestTextWithEmbedder(context.Background(), "Doc", "second version text", "scooter", docPath, embedder)
	if err != nil {
		t.Fatalf("second IngestTextWithEmbedder() error = %v", err)
	}
	if firstDocID == secondDocID {
		t.Fatal("expected new document ID on replacement")
	}

	var oldEmbeddingCount int
	if err := kdb.db.QueryRow(`
		SELECT COUNT(*) FROM chunk_embeddings
		WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)
	`, firstDocID).Scan(&oldEmbeddingCount); err != nil {
		t.Fatalf("query old embeddings count: %v", err)
	}
	if oldEmbeddingCount != 0 {
		t.Errorf("old document embeddings remaining = %d, want 0", oldEmbeddingCount)
	}

	var newEmbeddingCount int
	if err := kdb.db.QueryRow(`
		SELECT COUNT(*) FROM chunk_embeddings
		WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)
	`, secondDocID).Scan(&newEmbeddingCount); err != nil {
		t.Fatalf("query new embeddings count: %v", err)
	}
	if newEmbeddingCount == 0 {
		t.Error("expected embeddings for replacement document version")
	}
}

func TestStoreAndGetChunkEmbeddingValidation(t *testing.T) {
	kdb := openRetrievalTestDB(t)
	docID, err := kdb.IngestText("Vector Doc", "Chunk content for vector storage test.", "scooter", "vec.md")
	if err != nil {
		t.Fatalf("IngestText() error = %v", err)
	}

	var chunkID string
	if err := kdb.db.QueryRow(`SELECT id FROM chunks WHERE document_id = ? LIMIT 1`, docID).Scan(&chunkID); err != nil {
		t.Fatalf("query chunk ID: %v", err)
	}

	// Reject missing metadata or empty vector.
	if err := kdb.StoreChunkEmbedding("", "bge-m3", "v1", []float32{1, 0}); err == nil {
		t.Error("expected error for empty chunkID")
	}
	if err := kdb.StoreChunkEmbedding(chunkID, "", "v1", []float32{1, 0}); err == nil {
		t.Error("expected error for empty model")
	}
	if err := kdb.StoreChunkEmbedding(chunkID, "bge-m3", "", []float32{1, 0}); err == nil {
		t.Error("expected error for empty modelVersion")
	}
	if err := kdb.StoreChunkEmbedding(chunkID, "bge-m3", "v1", nil); err == nil {
		t.Error("expected error for empty vector")
	}

	// Reject non-finite values.
	if err := kdb.StoreChunkEmbedding(chunkID, "bge-m3", "v1", []float32{1, float32(math.NaN())}); err == nil {
		t.Error("expected error for NaN value in vector")
	}
	if err := kdb.StoreChunkEmbedding(chunkID, "bge-m3", "v1", []float32{1, float32(math.Inf(1))}); err == nil {
		t.Error("expected error for +Inf value in vector")
	}

	// Valid round-trip.
	want := []float32{0.25, -0.5, 0.75}
	if err := kdb.StoreChunkEmbedding(chunkID, "bge-m3", "v1", want); err != nil {
		t.Fatalf("StoreChunkEmbedding() error = %v", err)
	}

	got, err := kdb.GetChunkEmbedding(chunkID, "bge-m3", "v1")
	if err != nil {
		t.Fatalf("GetChunkEmbedding() error = %v", err)
	}
	if got.Dimensions != len(want) || len(got.Vector) != len(want) {
		t.Fatalf("got dimensions %d (len %d), want %d", got.Dimensions, len(got.Vector), len(want))
	}
	for i := range want {
		if got.Vector[i] != want[i] {
			t.Errorf("Vector[%d] = %v, want %v", i, got.Vector[i], want[i])
		}
	}

	// Missing model/version returns sql.ErrNoRows.
	if _, err := kdb.GetChunkEmbedding(chunkID, "bge-m3", "missing-version"); !errors.Is(err, sql.ErrNoRows) {
		t.Errorf("GetChunkEmbedding(missing) error = %v, want sql.ErrNoRows", err)
	}
}
