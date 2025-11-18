const qrcode = require('qrcode-terminal');
const { Client, LocalAuth, MessageMedia } = require('whatsapp-web.js');
const axios = require('axios');

const client = new Client({
    authStrategy: new LocalAuth()
});

client.on('qr', qr => {
    qrcode.generate(qr, { small: true });
    console.log('📱 امسح رمز QR للاتصال بالواتساب');
});

client.on('ready', () => {
    console.log('✅ البوت جاهز للعمل!');
});

client.on('message', async message => {
    try {
        const res = await axios.post('http://localhost:5000/process', {
            message: message.body,
            client_id: message.from
        });

        const replyText = res.data.reply || "❌ لم يتم استلام رد من السيرفر.";
        await message.reply(replyText);

    } catch (err) {
        console.log('❌ خطأ أثناء معالجة الرسالة:', err.message);
        await message.reply('❌ حدث خطأ أثناء معالجة طلبك. حاول لاحقًا.');
    }
});

client.initialize();
