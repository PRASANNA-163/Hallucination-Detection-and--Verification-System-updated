# Turning on accounts (sign up, sign in, Google) with Supabase

The app works without this, as a guest. Do these steps once to add accounts. It takes about 15 minutes.
Never put the `service_role` / secret key anywhere in this project. The app refuses to start accounts if you do.

## 1. Create the project
1. Go to https://supabase.com, sign in, click **New project**, give it any name and a database password, and wait until it is ready.
2. Open **Project Settings, then API**. Copy the **Project URL** and the **anon public key** (also called the publishable key).

## 2. Create the table
Open **SQL Editor, New query**, paste everything from `supabase/schema.sql`, click **Run**.
This creates the history table and the security rules so each user only sees their own rows.

## 3. Tell the app your keys
In the `backend` folder, copy `.env.example` to `.env` and fill in the two lines:
```
SUPABASE_URL=https://YOUR-PROJECT-REF.supabase.co
SUPABASE_ANON_KEY=your-anon-public-key
```
In PowerShell: `copy .env.example .env` then `notepad .env`. Restart the app after saving.

## 4. Allow the app's address
**Authentication, URL Configuration**: set **Site URL** to `http://localhost:8000` and add `http://localhost:8000/**` under **Redirect URLs**. Save.

## 5. Email sign up
**Authentication, Providers, Email** is on by default. While testing you can switch **Confirm email** off so new accounts work immediately. (Supabase's built-in email sender allows only a few emails per hour.)

## 6. Google sign in
1. Go to https://console.cloud.google.com, create or choose a project.
2. **APIs & Services, OAuth consent screen**: choose External, fill the app name and your email, and add your own Google address under **Test users**.
3. **APIs & Services, Credentials, Create credentials, OAuth client ID**, type **Web application**.
   Under **Authorized redirect URIs** add exactly: `https://YOUR-PROJECT-REF.supabase.co/auth/v1/callback`
   (Supabase shows this exact address under **Authentication, Providers, Google**.)
4. Copy the **Client ID** and **Client secret**.
5. In Supabase: **Authentication, Providers, Google**, switch it on, paste both values, **Save**.

## 7. Test it
Start the app, open http://localhost:8000, click **Account**, and try **Continue with Google** and the email form.
Run an analysis while signed in, then check **Table Editor, analyses** in Supabase: your row is there.

## Troubleshooting
- "Accounts are not set up yet": the `.env` file is missing, in the wrong folder, or the app was not restarted.
- "Google sign-in is not enabled": step 6.5 was not saved.
- Redirect error after Google: the redirect URI in step 6.3 or the URLs in step 4 do not match exactly.

## After you deploy (needed for links that open on a phone)
The emails Supabase sends (password reset, email confirmation) contain a link back to your app. If the app only runs on your laptop,
that link points to `localhost`, which a phone cannot open. After deploying (see `DEPLOY.md`):
1. **Authentication, URL Configuration**: set **Site URL** to your public address, for example `https://yourname-hallucheck.hf.space`.
2. Under **Redirect URLs** add `https://yourname-hallucheck.hf.space/**`. Keep the `http://localhost:8000/**` line for working on your computer.
3. On the host, set the variable `PUBLIC_URL` to the same public address (no slash at the end).
4. Google sign in needs no change: its redirect address is the Supabase one from step 6.
5. If Google says "access blocked" for other people: Google Cloud Console, OAuth consent screen, **Publish app** (otherwise only your test users can sign in).
