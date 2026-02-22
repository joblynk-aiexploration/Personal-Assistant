create table if not exists call_sessions (
  call_sid text primary key,
  from_number text,
  to_number text,
  state text default 'LISTENING',
  created_at timestamptz default now(),
  updated_at timestamptz default now()
);

create table if not exists assistant_profile (
  id bigserial primary key,
  user_key text not null,
  display_name text,
  timezone text,
  goals text,
  preferences text,
  created_at timestamptz default now(),
  updated_at timestamptz default now()
);

create table if not exists call_memory_summaries (
  id bigserial primary key,
  user_key text not null,
  summary text not null,
  created_at timestamptz default now()
);

create index if not exists idx_call_memory_summaries_user_key_created
  on call_memory_summaries(user_key, created_at desc);
