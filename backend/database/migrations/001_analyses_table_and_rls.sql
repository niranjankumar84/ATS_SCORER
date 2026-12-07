-- Migration: 001_analyses_table_and_rls.sql
-- Purpose: Idempotent schema, indexes, and strict Row Level Security policies
--          for user-scoped resume analysis history in Supabase.
-- Note: Do NOT drop existing tables or erase records.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS public.analyses (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    ats_score DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (ats_score >= 0 AND ats_score <= 100),
    keyword_match DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (keyword_match >= 0 AND keyword_match <= 100),
    missing_keywords JSONB NOT NULL DEFAULT '[]'::jsonb,
    analysis_result JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_analyses_user_created_at
    ON public.analyses (user_id, created_at DESC);

ALTER TABLE public.analyses ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public' AND tablename = 'analyses' AND policyname = 'Users can view own analyses'
    ) THEN
        CREATE POLICY "Users can view own analyses"
            ON public.analyses
            FOR SELECT
            TO authenticated
            USING (auth.uid() = user_id);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public' AND tablename = 'analyses' AND policyname = 'Users can insert own analyses'
    ) THEN
        CREATE POLICY "Users can insert own analyses"
            ON public.analyses
            FOR INSERT
            TO authenticated
            WITH CHECK (auth.uid() = user_id);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public' AND tablename = 'analyses' AND policyname = 'Users can delete own analyses'
    ) THEN
        CREATE POLICY "Users can delete own analyses"
            ON public.analyses
            FOR DELETE
            TO authenticated
            USING (auth.uid() = user_id);
    END IF;
END
$$;
