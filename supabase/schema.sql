-- Run this once in Supabase: SQL Editor -> New query -> paste -> Run.
-- Each signed-in user can only ever see, add or delete THEIR OWN rows (row-level security).

create table if not exists public.analyses (
  id          bigint generated always as identity primary key,
  user_id     uuid not null default auth.uid() references auth.users(id) on delete cascade,
  created_at  timestamptz not null default now(),
  question    text not null,
  answer      text not null,
  result      jsonb not null
);

alter table public.analyses enable row level security;

drop policy if exists "analyses_select_own" on public.analyses;
drop policy if exists "analyses_insert_own" on public.analyses;
drop policy if exists "analyses_delete_own" on public.analyses;

create policy "analyses_select_own" on public.analyses for select using (auth.uid() = user_id);
create policy "analyses_insert_own" on public.analyses for insert with check (auth.uid() = user_id);
create policy "analyses_delete_own" on public.analyses for delete using (auth.uid() = user_id);

create index if not exists analyses_user_created_idx on public.analyses (user_id, created_at desc);
