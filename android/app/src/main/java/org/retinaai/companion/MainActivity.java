package org.retinaai.companion;
import android.app.Activity;
import android.content.Intent;
import android.graphics.*;
import android.net.Uri;
import android.os.Bundle;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.security.MessageDigest;
import java.util.Locale;
import java.util.concurrent.Executors;
import java.util.concurrent.ExecutorService;

/** On-device file checks only. The system browser handles authenticated server access. */
public final class MainActivity extends Activity {
    private final ExecutorService jobs=Executors.newSingleThreadExecutor();
    private LinearLayout root;
    private TextView result;
    private EditText expected,host;
    private String pdfHash="";
    private int dp(int n){return Math.round(n*getResources().getDisplayMetrics().density);}
    private TextView label(String value,int size,int color){
        TextView text=new TextView(this);
        text.setText(value);text.setTextColor(color);text.setTextSize(size);
        text.setPadding(0,dp(10),0,dp(6));
        root.addView(text);return text;
    }
    private void button(String name,View.OnClickListener listener){
        Button b=new Button(this);b.setText(name);b.setTextColor(Color.WHITE);
        b.setBackgroundColor(0xff006e72);b.setOnClickListener(listener);
        LinearLayout.LayoutParams layout=new LinearLayout.LayoutParams(-1,dp(50));
        layout.setMargins(0,dp(8),0,dp(4));root.addView(b,layout);
    }
    private EditText field(String hint){
        EditText t=new EditText(this);t.setHint(hint);t.setSingleLine(true);
        t.setSaveEnabled(false);root.addView(t);return t;
    }
    private void pick(String type,int code){
        Intent i=new Intent(Intent.ACTION_GET_CONTENT).setType(type).addCategory(Intent.CATEGORY_OPENABLE);
        startActivityForResult(Intent.createChooser(i,"Choose a local file"),code);
    }
    @Override public void onCreate(Bundle state){
        super.onCreate(state);getWindow().setFlags(WindowManager.LayoutParams.FLAG_SECURE,WindowManager.LayoutParams.FLAG_SECURE);
        ScrollView scroll=new ScrollView(this);scroll.setBackgroundColor(0xfff4f8f8);
        root=new LinearLayout(this);root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(24),dp(42),dp(24),dp(46));scroll.addView(root);setContentView(scroll);
        label("RETINAAI    /    COMPANION V1.0",13,0xff006e72);
        label("Offline file checks",28,0xff102d39);
        label("Check image dimensions and brightness, or compare a PDF with the SHA-256 value shown on your workstation. Files stay on this device.",15,0xff395663);
        button("Check image",v->pick("image/*",1));
        button("Calculate report fingerprint",v->pick("application/pdf",2));
        result=label("Choose an image or report.",15,0xff006e72);
        result.setTextIsSelectable(true);result.setSaveEnabled(false);
        expected=field("Expected SHA-256 from Verify report");
        button("Compare fingerprint",v->{
            String match=expected.getText().toString().trim();
            if(pdfHash.isEmpty()||!match.matches("[a-fA-F0-9]{64}"))result.setText("Select a PDF and enter all 64 fingerprint characters.");
            else result.setText(pdfHash.equalsIgnoreCase(match)?"Exact file match. Check clinical approval separately.":"Different files. Verify the source.");
        });
        label("Clinic access",22,0xff102d39);
        host=field("https://your-approved-clinic-host");
        button("Open workstation in browser",v->{
            Uri u=Uri.parse(host.getText().toString().trim());
            if(!"https".equals(u.getScheme())||u.getHost()==null||u.getUserInfo()!=null){
                result.setText("Enter a trusted HTTPS clinic address.");return;
            }
            try{startActivity(new Intent(Intent.ACTION_VIEW,u));}
            catch(Exception ex){result.setText("No browser available.");}
        });
        label("Research use only. Image checks do not grade disease or establish clinical image quality. AI inference runs on the workstation.",13,0xff395663);
    }
    private String inspect(Uri uri)throws Exception{
        BitmapFactory.Options opt=new BitmapFactory.Options();opt.inJustDecodeBounds=true;
        try(InputStream in=getContentResolver().openInputStream(uri)){BitmapFactory.decodeStream(in,null,opt);}
        int w=opt.outWidth,h=opt.outHeight;
        if(w<1||h<1||(long)w*h>40000000)return "Unsupported dimensions or image over 40 megapixels.";
        opt.inJustDecodeBounds=false;opt.inSampleSize=1;
        while(Math.max(w,h)/opt.inSampleSize>512)opt.inSampleSize*=2;
        Bitmap b;
        try(InputStream in=getContentResolver().openInputStream(uri)){b=BitmapFactory.decodeStream(in,null,opt);}
        if(b==null)throw new IOException();
        double lum=0;
        for(int y=0;y<b.getHeight();y++)for(int x=0;x<b.getWidth();x++){
            int c=b.getPixel(x,y);lum+=.299*Color.red(c)+.587*Color.green(c)+.114*Color.blue(c);
        }
        lum/=b.getWidth()*b.getHeight();b.recycle();
        return String.format(Locale.ROOT,"%d × %d px · Mean brightness %.1f / 255. ",w,h,lum)+(Math.min(w,h)<224?"Below minimum dimensions.":"Check both eyes in RetinaAI.");
    }
    private String fingerprint(Uri uri)throws Exception{
        MessageDigest hash=MessageDigest.getInstance("SHA-256");
        try(InputStream in=getContentResolver().openInputStream(uri)){
            byte[] buf=new byte[32768];int read,total=0;
            while((read=in.read(buf))!=-1){total+=read;if(total>41943040)throw new IOException();hash.update(buf,0,read);}
        }
        StringBuilder out=new StringBuilder();
        for(byte b:hash.digest())out.append(String.format(Locale.ROOT,"%02x",b&255));
        return out.toString();
    }
    @Override protected void onActivityResult(int request,int status,Intent intent){
        super.onActivityResult(request,status,intent);
        if(status!=RESULT_OK||intent==null||intent.getData()==null)return;
        final Uri uri=intent.getData();result.setText("Reading file…");pdfHash="";
        jobs.submit(()->{
            try{
                final String s=request==1?inspect(uri):fingerprint(uri);
                runOnUiThread(()->{pdfHash=request==2?s:"";result.setText(s);});
            }catch(Exception ex){runOnUiThread(()->result.setText("File unreadable or too large."));}
        });
    }
    @Override protected void onDestroy(){jobs.shutdownNow();super.onDestroy();}
}
