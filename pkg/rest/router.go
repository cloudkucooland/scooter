package rest

import (
	"log"
	"net/http"
	"time"
)

func NewRouter() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/v1/models", HandleListModels)
	mux.HandleFunc("/v1/chat/completions", HandleChatCompletions)
	mux.HandleFunc("/v1/images/generations", HandleImageGenerations)

	return corsMiddleware(loggingMiddleware(mux))
}

func corsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusOK)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func loggingMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		next.ServeHTTP(w, r)
		log.Printf("[REST] %s %s took %v", r.Method, r.URL.Path, time.Since(start))
	})
}
